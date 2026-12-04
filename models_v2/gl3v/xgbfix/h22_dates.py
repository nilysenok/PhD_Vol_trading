"""Лист H22, П8 — вклад дат прогноза в М17 (дополнение 04.12 по замечанию проверяющего, на вердикт не влияет; порога нет).

Вклад строки (дата d, бумага i) = потеря / (n_i · 17), n_i — число строк бумаги в окне; сумма вкладов всех строк = М17 (то же определение, что `common.m17`).
Вклад даты — сумма вкладов её строк. Бутстрап — тот же поток выборок, что П4 (`h22_boot`: блок 44, B = 9999, seed 2811).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import h22_boot as B
from . import h22_core as C
from . import h22_data as D

STATUS = "дополнение 04.12 по замечанию проверяющего, на вердикт не влияет"
SHARES = (0.5, 0.8)  # доли М17, набираемые первыми по вкладу датами
WITHOUT = (0, 1, 5, 10)  # М17 без стольких худших дат
TOP = 10
LABELS = ("0 раз", "1 раз", "≥ 2 раз")


def row_contrib(L: pd.DataFrame, years=C.YEARS) -> pd.DataFrame:
    """Строки окна с вкладом `c` в М17; не 17 бумаг (в т.ч. пустая лента) — M17Refusal (через `q_ticker`)."""
    n_t = len(C.q_ticker(L, years))
    sub = L[L["year"].isin(list(years))]
    n = sub.groupby("ticker")["a"].transform("size")
    return sub.assign(c=sub["a"] / (n * n_t))


def target_dates(frame: pd.DataFrame, h: int) -> pd.DataFrame:
    """Дата цели t⁺ (дата строки той же бумаги через h позиций, как в `h22_data.strict_keys`): по дате — наименьшая и наибольшая среди бумаг."""
    f = frame.sort_values(["ticker", "date"])
    tp = f.assign(tp=f.groupby("ticker")["date"].shift(-h)).groupby("date")["tp"]
    return pd.DataFrame({"tplus": tp.min(), "tplus_max": tp.max()})


def by_date(L: pd.DataFrame, tplus: pd.DataFrame | None = None, years=C.YEARS) -> pd.DataFrame:
    """Даты по убыванию вклада (при равенстве — по дате): contrib, share, cum_share, n_tickers, n_above_median (бумаг со строкой даты выше СВОЕЙ медианной потери), t⁺."""
    r = row_contrib(L, years)
    r = r.assign(above=r["a"] > r.groupby("ticker")["a"].transform("median"))
    g = r.groupby("date").agg(contrib=("c", "sum"), n_tickers=("a", "size"), n_above_median=("above", "sum"))
    g = g.iloc[np.lexsort((g.index.to_numpy(), -g["contrib"].to_numpy()))]
    g["share"] = g["contrib"] / g["contrib"].sum()
    g["cum_share"] = g["share"].cumsum()
    if tplus is not None:
        g = g.join(tplus)
    return g


def dates_to_share(cum_share, p: float) -> int:
    """Наименьшее число первых по вкладу дат, чья накопленная доля ≥ p (граница включительно)."""
    return int((np.asarray(cum_share, float) < p).sum()) + 1


def summary(g: pd.DataFrame, m17: float) -> pd.DataFrame:
    """P8_SVODKA: число дат, М17 по вкладам, сколько дат дают 50 % и 80 % М17, первая дата и её доля."""
    rows = [("n_dates", len(g), ""), ("m17_sum_contrib", float(g["contrib"].sum()), "сумма вкладов; = М17 окна"), ("m17", m17, "common.m17")]
    for p in SHARES:
        k = dates_to_share(g["cum_share"], p)
        rows += [(f"dates_to_{int(p * 100)}", k, f"доля дат {k / len(g):.6f}"), (f"share_dates_{int(p * 100)}", k / len(g), "")]
    top = g.iloc[0]
    rows += [("top_date", g.index[0].date().isoformat(), ""), ("top_contrib", float(top["contrib"]), "в единицах QLIKE"), ("top_share", float(top["share"]), "доля М17")]
    return pd.DataFrame(rows, columns=["item", "value", "note"]).assign(status=STATUS)


def top_table(g: pd.DataFrame, n: int = TOP) -> pd.DataFrame:
    """P8_TOP10: n дат с наибольшим вкладом."""
    t = g.head(n).reset_index().rename(columns={"index": "date"})
    t.insert(0, "rank", range(1, len(t) + 1))
    return t[["rank", "date", "tplus", "tplus_max", "contrib", "share", "cum_share", "n_above_median", "n_tickers"]]


def months_table(g: pd.DataFrame, n_top: int = TOP) -> pd.DataFrame:
    """P8_MESYACY: распределение по месяцам двух наборов дат — 10 с наибольшим вкладом и набирающих 50 % М17."""
    k50 = dates_to_share(g["cum_share"], 0.5)
    rows = []
    for name, part in ((f"top{n_top}", g.head(n_top)), (f"to_50pct_{k50}_dates", g.head(k50))):
        m = part.groupby(part.index.to_period("M").astype(str)).agg(n_dates=("contrib", "size"), contrib=("contrib", "sum"), share=("share", "sum"))
        rows += [{"set": name, "month": k} | r.to_dict() for k, r in m.iterrows()]
    return pd.DataFrame(rows)


def without_table(L: pd.DataFrame, g: pd.DataFrame, years=C.YEARS, ks=WITHOUT) -> pd.DataFrame:
    """P8_BEZ_DAT: М17 окна, пересчитанный без k худших по вкладу дат (строки убираются из таблицы, n_i пересчитываются)."""
    base = C.m17_of(L, years)
    rows = []
    for k in ks:
        gone = list(g.index[:k])
        m = C.m17_of(L[~L["date"].isin(gone)], years)
        rows.append({"k": k, "m17_without": m, "change_pct": 100 * (m / base - 1), "removed": ";".join(d.date().isoformat() for d in gone)})
    return pd.DataFrame(rows)


def count_groups(x: np.ndarray, k: np.ndarray, goal: float = C.GOAL) -> pd.DataFrame:
    """Бутстрап по числу вхождений k одной даты в выборку: для 0 / 1 / ≥ 2 раз — число выборок, вероятность, доля М17* ≥ цели внутри группы, доля группы среди всех выборок ≥ цели."""
    total = int(np.count_nonzero(x >= goal))
    rows = []
    for lab, m in zip(LABELS, (k == 0, k == 1, k >= 2)):
        n = int(m.sum())
        rows.append({"group": lab, "n": n, "prob": n / len(x), "share_ge_cond": B.share_ge(x[m], goal) if n else float("nan"),
                     "share_of_all_ge": int(np.count_nonzero(x[m] >= goal)) / total if total else float("nan")})
    rows.append({"group": "все", "n": len(x), "prob": 1.0, "share_ge_cond": B.share_ge(x, goal), "share_of_all_ge": 1.0 if total else float("nan")})
    return pd.DataFrame(rows)


def boot_by_top_date(L: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """P8_BUTSTRAP_DATA: основная схема П4 (блок 44, B = 9999, seed 2811); группы — по числу вхождений даты `day` (дата с наибольшим вкладом)."""
    x, k = B.dates_with_count(L, day, B.BLOCK_MAIN, B.B_MAIN, B.SEED)
    t = count_groups(x, k)
    return t.assign(top_date=day.date().isoformat(), B=B.B_MAIN, seed=B.SEED, block=B.BLOCK_MAIN, goal=C.GOAL)


def weekend_table(L: pd.DataFrame) -> pd.DataFrame:
    """P7_VYHODNYE: что исключает окно «без выходных сессий» (дата прогноза в субботу или воскресенье) и сколько из этого — до 2025 года."""
    wk = L[L["date"].dt.dayofweek >= 5]
    pre = wk[wk["date"].dt.year < 2025]
    items = [("rows_osn", len(L)), ("rows_weekend", len(wk)), ("dates_weekend", wk["date"].nunique()), ("rows_saturday", int((wk["date"].dt.dayofweek == 5).sum())),
             ("rows_sunday", int((wk["date"].dt.dayofweek == 6).sum())), ("rows_weekend_before_2025", len(pre)), ("dates_weekend_before_2025", pre["date"].nunique()),
             ("rows_sunday_before_2025", int((pre["date"].dt.dayofweek == 6).sum())), ("rows_weekend_2025", len(wk) - len(pre)), ("rows_nowk", len(L) - len(wk))]
    return pd.DataFrame(items, columns=["item", "value"]).assign(source="common/m17_extra.extra_cols (dayofweek ≥ 5); VERIFY_H22.md п. 4")


def build(L: pd.DataFrame, frame: pd.DataFrame) -> dict:
    """Все таблицы П8 и П7_VYHODNYE: имя -> DataFrame. L — таблица потерь основного окна, frame — кадр ряда (для дат цели)."""
    g = by_date(L, target_dates(frame, D.H))
    return {"P7_VYHODNYE": weekend_table(L), "P8_SVODKA": summary(g, C.m17_of(L)), "P8_TOP10": top_table(g), "P8_MESYACY": months_table(g),
            "P8_BEZ_DAT": without_table(L, g), "P8_BUTSTRAP_DATA": boot_by_top_date(L, g.index[0])}
