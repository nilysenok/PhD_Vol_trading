"""Общая часть диагностики листа В6-H22R3 (LightGBM h22, третий набор: дивидендный сигнал и календарь событий на дату цели). Только dev: t⁺ ≤ 31.12.2021.

Кадр, защита окна и слои — импортом из диагностики второго набора (`gipotezy_h22_r2/diag/r2_lib.py`, `r2_dop.py`, `r2_ryady.py`), без правки.
Добавлено: принятые ряды листа H22C (S4 и ансамбль F3 × MON под слоями — файлы `data/regen/gl3v_lgbm/h22c/`), события свода Д8 (правило слоя K1:
`models_v2/gl3v/t4c5/events.py` — импорт `with_gap`, `g2_rows`), закрытия основной сессии дня d, счётчики закрытых пар по группам.
Обучений бустинга нет. Все числа — «потолок / диагностика»: варианты просмотрены на том же dev.
Отказ (SystemExit): путь с full / fwd / OTL / PROTOKOL_OTLOZH; строка с t⁺ > 31.12.2021; событие с датой гэпа > 31.12.2021; бар позже 31.12.2021.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "gipotezy_h22_r2" / "diag"))
import r2_dop as DP  # noqa: E402
import r2_lib as L  # noqa: E402
import r2_ryady as RY  # noqa: E402

M = L.M
from models_v2.gl3v.t4c5 import events as EV  # noqa: E402  (правило даты гэпа и g² слоя K1; только импорт)

CUT = L.CUT
H = 22
SVOD = "docs/issledovaniya/div_sverka_svod.csv"
SRC = "docs/otchety/gl3v/T4/K1/INV_SOURCES.csv"
CORP = "data/corporate_actions.csv"
BARS = "data/iss_check/bars_10m/{}.parquet"  # dev-бары M10; читаются с фильтром begin < 2022-01-01
K1_REF = "data/regen/gl3v/T4/T4K1H22.X.LGBM.dev_h22.parquet"  # сохранённый ряд «LGBM + K1» листа Р8-K1 (dev): сверка строк и g²
S4_REL, ENS_REL = "data/regen/gl3v_lgbm/h22c/S4.h22.dev.parquet", "data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet"
M17_S4, M17_ENS, M17_K1F3 = 0.492489, 0.434459, 0.50347  # OTCHET_V5_H22C.md; K1_DEV.md разд. 4 (LGBM h22 с K1)
YEARS = range(2017, 2022)
SVOD_END = pd.Timestamp("2022-01-31")  # строки свода с реестром позже не используются (гэп ≤ 31.12.2021 им не принадлежит)
SPIKE = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))  # даты цели эпизода 2020 года: столбец «без t⁺ 2020-02…04»
BASE_NAME = {"s4": "S4", "ens": "ENS", "f": "F3", "s4d": "S4 (диагн.)"}


def ql(y, f):
    return M.ql(y, f)


def closes() -> pd.DataFrame:
    """Закрытие основной сессии (последний бар 10:00…18:40) по (бумага, дата), только бары раньше 2022-01-01 — P_d слоя K1."""
    out = []
    for t in M.TICKERS:
        b = ds.dataset(M.src(BARS.format(t))).to_table(columns=["begin", "close"], filter=ds.field("begin") < pd.Timestamp("2022-01-01").to_pydatetime()).to_pandas()
        if b["begin"].max() > CUT + pd.Timedelta(days=1):
            raise SystemExit(f"отказ: бары {t} позже 31.12.2021")
        hm = b["begin"].dt.strftime("%H:%M")
        b = b[(hm >= "10:00") & (hm <= "18:40")].sort_values("begin")
        c = b.groupby(b["begin"].dt.normalize())["close"].last()
        out.append(pd.DataFrame({"ticker": t, "date": c.index, "close": c.to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def events(cal: np.ndarray) -> pd.DataFrame:
    """События свода Д8 с датой гэпа ≤ 31.12.2021: ticker, record_date, dps (в единицах цен), announce_pit, gap, klass (класс второго источника), verified, strict.
    Годность — как у слоя K1: godna_korr = 1, DPS > 0, announce_pit есть. Единицы: DPS × k для реестров раньше консолидации k:1 со статусом provider_adjusted (VTBR 5000:1).
    strict = 0 — второй источник только агрегаторы (Д8 в строгом прочтении, `K1_CARD.md` разд. 1)."""
    s = pd.read_csv(M.src(SVOD), parse_dates=["record_date", "announce_pit"])
    s = s[s["record_date"] <= SVOD_END]
    s = s[(s["godna_korr"].astype(int) == 1) & (s["dps_rub"] > 0) & s["announce_pit"].notna()].rename(columns={"dps_rub": "dps"})
    k = pd.read_csv(M.src(SRC), parse_dates=["record_date"])
    k = k[k["period"] == "dev"][["ticker", "record_date", "dps", "src2_klass", "verified"]].drop_duplicates(["ticker", "record_date", "dps"])
    s = s.merge(k.rename(columns={"src2_klass": "klass"}), on=["ticker", "record_date", "dps"], how="left")
    s["klass"] = s["klass"].fillna("нет строки сверки")
    c = pd.read_csv(M.src(CORP))
    for r in c.itertuples(index=False):
        m = pd.Series(str(r.kind)).str.extract(r"обратный сплит\s*(\d+)\s*:\s*1")[0].iloc[0]
        if isinstance(m, str) and str(r.status) == "provider_adjusted":
            s.loc[(s["ticker"] == r.ticker) & (s["record_date"] < pd.Timestamp(r.date)), "dps"] *= float(m)
    ev = EV.with_gap(s[["ticker", "record_date", "dps", "announce_pit", "klass", "verified"]].reset_index(drop=True), cal)
    ev = ev[ev["gap"] <= CUT].reset_index(drop=True)
    if len(ev) and ev["gap"].max() > CUT:
        raise SystemExit("отказ: событие с датой гэпа > 31.12.2021")
    ev["strict"] = (ev["klass"] != "только агрегаторы").astype(int)
    return ev


def frame() -> tuple:
    """Кадр dev второго набора + принятые ряды H22C (S4, ансамбль) + диагностические S4 и ансамбль по зёрнам + закрытие дня d."""
    D, C, P, X = L.frame()
    if D["tp"].max() > CUT or P["date"].max() > CUT:
        raise SystemExit("отказ: дата позже 31.12.2021")
    D["s4"], D["ens"] = L.read_series(S4_REL, D), L.read_series(ENS_REL, D)
    coef = DP.cal_coef(D, X)

    def s4v(v):
        D["_b"] = v
        D["_c"] = DP.h_cap(D, C, "_b")[0]
        return DP.h_cal(D, C, "_c", coef)[0]
    mon = DP.seed_files("T3c11.M22", D)
    for s in M.SEEDS:
        D[f"s4_{s}"] = s4v(D[f"s3_{s}"].to_numpy())
        D[f"ens_{s}"] = s4v(L.layers(C, D, RY.gmix(D[f"s{s}"].to_numpy(), mon[s], 0.5)))
    D["s4d"] = s4v(D["s3"].to_numpy())  # S4 кодом диагностики (0,492547) — база для переоценки слоёв
    D.drop(columns=["_b", "_c"], inplace=True)
    cl = closes()
    D["close"] = D[["ticker", "date"]].merge(cl, on=["ticker", "date"], how="left")["close"].to_numpy()
    return D, C, P, X, cl


def m17(D: pd.DataFrame, f, mask: np.ndarray | None = None) -> float:
    """М17: среднее по бумагам от среднего QLIKE бумаги; mask — только эти строки."""
    q = pd.Series(ql(D["rv"], f), index=D.index)
    t = D["ticker"]
    if mask is not None:
        q, t = q[mask], t[mask]
    return float(q.groupby(t).mean().mean())


def eff(D: pd.DataFrame, f, b, mask: np.ndarray | None = None) -> float:
    """Эффект кандидата f к базе b по М17, % (плюс — кандидат лучше)."""
    return 100 * (1 - m17(D, f, mask) / m17(D, b, mask))


def no_spike(D: pd.DataFrame) -> np.ndarray:
    """Строки, чья дата цели вне 2020-02…04."""
    return ~((D["tp"] >= SPIKE[0]) & (D["tp"] <= SPIKE[1])).to_numpy()


def share(D: pd.DataFrame, f, mask: np.ndarray) -> float:
    """Доля М17 ряда f, приходящаяся на строки mask, %: Σ по бумагам (сумма потерь строк mask / число строк бумаги) / 17 / М17."""
    q = pd.Series(ql(D["rv"], f), index=D.index)
    n = D.groupby("ticker")["rv"].size()
    return float(100 * ((q * mask).groupby(D["ticker"]).sum() / n).mean() / (q.groupby(D["ticker"]).sum() / n).mean())


def rows_on(D: pd.DataFrame, keys: pd.DataFrame, col: str = "tp") -> np.ndarray:
    """Строки кадра, у которых (бумага, col) есть среди keys[ticker, date]."""
    if not len(keys):
        return np.zeros(len(D), bool)
    return np.asarray(pd.MultiIndex.from_frame(D[["ticker", col]]).isin(pd.MultiIndex.from_frame(keys[["ticker", "date"]])))


def shift_cal(dates, cal: np.ndarray, k: int) -> pd.DatetimeIndex:
    """Дата на k сессий общего календаря позже (k < 0 — раньше); за краем — NaT. Без переноса через край."""
    i = np.searchsorted(cal, np.asarray(dates, "datetime64[ns]")) + k
    ok = (i >= 0) & (i < len(cal))
    return pd.DatetimeIndex(np.where(ok, cal[np.clip(i, 0, len(cal) - 1)], np.datetime64("NaT")))


def g2(D: pd.DataFrame, ev: pd.DataFrame, cl: pd.DataFrame, pit: bool = True) -> np.ndarray:
    """g² слоя K1 по строкам: событие с датой гэпа = t⁺ строки и (pit) announce_pit ≤ d; g = ln(1 − ΣDPS / P_d), P_d — закрытие дня d."""
    e = ev[["ticker", "record_date", "dps", "announce_pit", "gap"]]
    if not pit:
        e = e.assign(announce_pit=pd.Timestamp("1900-01-01"))
    return EV.g2_rows(D[["date", "ticker", "tp"]], e, cl)


def closed(D: pd.DataFrame, val: np.ndarray, mask: np.ndarray, group: np.ndarray | None = None) -> tuple:
    """Сумма val и число закрытых пар (t⁺ ≤ d) среди строк mask для каждой строки кадра; group — только пары своей группы (бумаги)."""
    d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")
    S, N = np.zeros(len(D)), np.zeros(len(D))
    for g in ([None] if group is None else np.unique(group)):
        m = mask if g is None else mask & (group == g)
        o = np.argsort(tp[m], kind="stable")
        n = np.searchsorted(tp[m][o], d, side="right")
        cs = np.concatenate([[0.0], np.cumsum(np.asarray(val, float)[m][o])])[n]
        sel = np.ones(len(D), bool) if g is None else (group == g)
        S[sel], N[sel] = cs[sel], n[sel]
    return S, N


def row(C, name: str, f: np.ndarray, base, kind: str, note: str = "", seeds=None) -> dict:
    """Строка таблицы гипотез: кандидат f против базы (имя столбца кадра или массив): М17, годы, бумаги, p DM NW лаг 21 односторонний — тот же код, что у первого
    и второго набора; эффект без дат цели 2020-02…04. seeds — функция (имя ряда зерна) → кандидат на зерне; эффект к базе того же зерна (только для базы-столбца)."""
    D = C.D
    r = C.row(name, f, kind, base=base)
    b = D[base].to_numpy() if isinstance(base, str) else np.asarray(base)
    out = {"ряд": name, "вид": kind, "база": BASE_NAME.get(base, base) if isinstance(base, str) else "см. имя", "M17_dev": r["M17_dev"], "эффект_%": r["эффект_%"]}
    out.update({f"эфф_{y}_%": r[f"эфф_{y}_%"] for y in YEARS})
    out.update({"лет_лучше": r["лет_лучше"], "худший_год_%": r["худший_год_%"], "бумаг_лучше": r["бумаг_лучше"], "p_DM": r["DM_NW_p1"], "эффект_без_t+_2020-02…04_%": eff(D, f, b, no_spike(D))})
    out["зёрна_%"] = "" if seeds is None else " / ".join(f"{C.row('', seeds(f'{base}_{s}'), '', base=f'{base}_{s}')['эффект_%']:+.2f}" for s in M.SEEDS)
    out["примечание"] = note
    return out


def perm_row(name: str, base: str, D: pd.DataFrame, b: np.ndarray, cand: np.ndarray, perms: list) -> dict:
    """Строка контроля перестановкой дат событий: средний М17 перестановок; в столбце p — p перестановки = (1 + #{М17 перестановки ≤ М17 кандидата}) / (N + 1)."""
    pm, mb, mc = [m17(D, p) for p in perms], m17(D, b), m17(D, cand)
    return {"ряд": name, "вид": "контроль", "база": BASE_NAME.get(base, base), "M17_dev": float(np.mean(pm)), "эффект_%": 100 * (1 - float(np.mean(pm)) / mb),
            "p_DM": (1 + sum(x <= mc for x in pm)) / (len(pm) + 1),
            "примечание": f"эффект перестановок: мин {100 * (1 - max(pm) / mb):+.3f} %, макс {100 * (1 - min(pm) / mb):+.3f} %; в столбце p — p перестановки (наименьшее возможное {1 / (len(pm) + 1):.2f})"}


compare = L.compare
