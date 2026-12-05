"""Лист В15-S0: сборка таблицы AUDIT_S0.csv (211 внешних признаков) и состава чистого набора. Только dev; сеть и запрещённые файлы не читаются."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_s0 import audit as AU, pravila as P, raw as RW

DISS_REL = "moex_volatility/data/features/features_all.parquet"
PIT_REL = "data/regen/features_pit_v3.parquet"
EXPECT_S = {"bars": 0, "le": 0, "lt": 1, "m30": 1}  # ожидаемый сдвиг пика Д1: 0 — информация дня строки, +1 — не раньше следующей строки
FIX = {"bars": "значения по барам с begin ≤ 18:50 (срез проекта)", "lt": "as-of строго до d: последнее наблюдение с меткой < d (сдвиг на 1 сессию)",
       "m30": "доступно с (конец месяца метки + 30 дней), as-of", "le": "as-of по дате вступления в силу (без сдвига)"}
SCOPE_PAN = ["date", "ticker", "rv"]


def read_matrix(root, rel: str, cols: list) -> pd.DataFrame:
    """Внешние признаки по датам (строки dev; дата-уровень: у всех бумаг даты одно значение — проверяется)."""
    t = ds.dataset(str(Path(root) / rel)).to_table(columns=["date", "ticker"] + cols, filter=ds.field("date") <= RW.CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > RW.CUT or (t.groupby("date")[cols].nunique(dropna=False).max() > 1).any():
        raise SystemExit(f"отказ: {rel}: дата позже границы или признак не дата-уровня")
    return t.drop_duplicates("date").set_index("date").sort_index()[cols]


def read_panel(root) -> pd.DataFrame:
    t = ds.dataset(str(Path(root) / DISS_REL)).to_table(columns=SCOPE_PAN, filter=ds.field("date") <= RW.CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    return t


def base_series(cols: list) -> dict:
    """Базовый столбец источника для Д1: у индекса — rv_<имя>, у Yahoo и макро — уровень ряда; {источник: (столбец, вид)}."""
    out = {}
    for c in cols:
        g, s, k = P.parse(c)
        if k in ("level_rv", "level"):
            out[s] = (c, k)
    return out


def one_side(M: pd.DataFrame, V_full: pd.DataFrame, V_tr: pd.DataFrame, cols: list, target: pd.Series) -> pd.DataFrame:
    """Сводка по матрице: воспроизведение, усечение — по признакам; Д1 — по источнику (приращения базового ряда; оконные признаки — функции тех же строк источника)."""
    out = AU.chg_counts(M, V_full, V_tr, cols)
    out["repro"] = AU.repro(M, V_full, cols)
    b = base_series(cols)
    sc = AU.shift_corr(M, target, {c: k for c, k in b.values()})
    d1 = pd.DataFrame({c: sc.loc[b[P.parse(c)[1]][0], ["peak_s", "informative", "peak_corr"]] for c in cols}).T
    return out.join(d1)


def build(root, repo) -> tuple:
    """(таблица AUDIT_S0 по 211 признакам, словарь чисел для отчёта)."""
    cols = P.feature_cols(root)
    _, ext = P.split_cols(cols)
    raw, B = RW.Raw(root), RW.load_builder(repo)
    dates = AU.test_dates(raw.cal)
    Md, Mp = read_matrix(root, DISS_REL, ext), read_matrix(root, PIT_REL, ext)
    full = {m: RW.features(raw, B, m) for m in ("fresh", "rule")}
    tr = {m: AU.trunc_values(raw, B, m, dates, ext) for m in ("fresh", "rule")}
    target = AU.market_target(read_panel(root))
    D = one_side(Md, full["fresh"], tr["fresh"], ext, target)
    T = one_side(Mp, full["rule"], tr["rule"], ext, target)
    rows = []
    for c in ext:
        g, s, k = P.parse(c)
        rule, proof = P.RULE[s], P.PROOF[s]
        vd, cd = AU.verdict(D.at[c, "repro"], int(D.at[c, "chg_M"]), proof)
        vp, cp = AU.verdict(T.at[c, "repro"], int(T.at[c, "chg_M"]), proof)
        d1d, d1p = _d1_flag(D.loc[c], EXPECT_S[rule], k), _d1_flag(T.loc[c], EXPECT_S[rule], k)
        if vd == "чист" and d1d == "да":
            vd, cd = "неясно", "сдвиг Д1: пик корреляции раньше допустимого"
        if vp == "чист" and d1p == "да":
            vp, cp = "неясно", "сдвиг Д1: пик корреляции раньше допустимого"
        rows.append({"признак": c, "группа": g, "источник": s, "вид": k, "правило_доступности": rule, "доказательство_даты": proof,
                     "diss_воспроизведено": round(D.at[c, "repro"], 6), "diss_усечение_изменило_из_%d" % len(dates): int(D.at[c, "chg_M"]), "diss_пик_сдвига_Д1": int(D.at[c, "peak_s"]),
                     "diss_Д1_подозрение": d1d, "вердикт": vd, "причина": cd, "pit_v3_воспроизведено": round(T.at[c, "repro"], 6), "pit_v3_усечение_изменило_из_%d" % len(dates): int(T.at[c, "chg_M"]),
                     "pit_v3_пик_сдвига_Д1": int(T.at[c, "peak_s"]), "pit_v3_Д1_подозрение": d1p, "вердикт_pit_v3": vp, "причина_pit_v3": cp,
                     "как_исправить": "исправлять не нужно (чист)" if vd == "чист" else FIX[rule],
                     "в_чистом_S0": "да" if vp == "чист" else "нет", "в_условном_S0": "да" if (vp == "чист" or cp.startswith("дата доступности")) else "нет"})
    df = pd.DataFrame(rows)
    nums = {"дат усечения": len(dates), "первая": str(dates[0].date()), "последняя": str(dates[-1].date())}
    return df, nums


def _d1_flag(r: pd.Series, expected: int, kind: str) -> str:
    """«да» — Д1 информативен и пик сдвига раньше ожидаемого (информация строки из будущего); «н/д» — не информативен. У lag1 информация на строку старше (пик источника + 1)."""
    if not bool(r["informative"]):
        return "н/д"
    return "да" if r["peak_s"] + (1 if kind == "lag1" else 0) < expected else "нет"


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Счёт вердиктов по группам источников: чист / заглядывает / неясно (матрица диссертации) и чист по pit_v3."""
    g = df.assign(кл=df["группа"] + ":" + df["источник"])
    a = g.pivot_table(index="группа", columns="вердикт", values="признак", aggfunc="count", fill_value=0)
    b = g.pivot_table(index="группа", columns="вердикт_pit_v3", values="признак", aggfunc="count", fill_value=0).add_prefix("pit_v3 ")
    return a.join(b).fillna(0).astype(int)
