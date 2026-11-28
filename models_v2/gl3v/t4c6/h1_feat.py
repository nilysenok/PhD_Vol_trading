"""Р5-C6H1: признаки ступеней N1 (ночная часть RV) и G2 (размах внутри баров); карточка C6_CARD_h1.md разд. 3. Без счёта QLIKE.

N1 (бары файла подряд, `allb`; дата — дата бара):
- RV_b,d = Σ ln²(close_i/close_{i-1}) по всем барам даты d (как `c1_m10.rv_diss`);
- N_d = r₁² − ln²(c₁/o₁), r₁ = ln(c₁/закрытие предыдущего бара) — ночная часть; I_d = RV_b,d − N_d;
- N̄_d — среднее max(N, 0) по 250 прошлым сессиям бумаги, строго < d, не меньше 60 наблюдений, иначе NaN (строка = база);
- q_d = ln RV_b,d − ln(I_d + N̄_d).
G2 (бары основной сессии): RR_d = Σ_k ln²(H_k/L_k)/(4 ln 2); x_G = ln(RR_d / rvc_d), rvc_d = Σ r² (шкала С, r₁ = ln(c/o)).
Всё в день d — данные ≤ закрытия d. Бары — только ≤ 2025-12-31 (`LIMIT`); дальше `ScopeError`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M

NBAR_WIN, NBAR_MIN, MIN_BARS = 250, 60, M.MIN_BARS
LIMIT = M.END
FOUR_LN2 = 4.0 * np.log(2.0)


def read_bars(t: str, end: pd.Timestamp = LIMIT) -> pd.DataFrame:
    """Все бары файла бумаги с begin ≤ end (end ≤ LIMIT): begin, open, high, low, close."""
    if end > LIMIT:
        raise data.ScopeError(f"{t}: чтение до {end.date()} за границей {LIMIT.date()}")
    cut = end + pd.Timedelta(days=1)
    b = pd.read_parquet(M.BARS / f"{t}.parquet", filters=[("begin", "<", cut)], columns=["begin", "open", "high", "low", "close"])
    if len(b) and b["begin"].max() >= cut:
        raise data.ScopeError(f"{t}: бары > {end.date()}")
    return b.sort_values("begin").reset_index(drop=True)


def session_days(main: pd.DataFrame) -> pd.DatetimeIndex:
    """Сессии шкалы С: будни с ≥ 42 барами основной сессии (как `c1_m10.day_table`)."""
    k = main.groupby(main["begin"].dt.normalize()).size()
    k = k[(k >= MIN_BARS) & (k.index.dayofweek < 5)]
    return pd.DatetimeIndex(k.index)


def rv_total(allb: pd.DataFrame) -> pd.Series:
    """RV_b,d: все бары подряд, ночной разрыв входит."""
    return M.rv_diss(allb)


def first_open(allb: pd.DataFrame) -> pd.Series:
    """open первого бара своей даты."""
    return allb.groupby(allb["begin"].dt.normalize())["open"].first()


def nbar(nplus: pd.Series) -> pd.Series:
    """N̄_d: среднее по 250 сессиям строго до d (сдвиг на 1), минимум 60 наблюдений."""
    return nplus.shift(1).rolling(NBAR_WIN, min_periods=NBAR_MIN).mean()


def night_part(allb: pd.DataFrame) -> pd.DataFrame:
    """По датам баров: rv, n (ночная часть), i (= rv − n), ok (есть open первого бара и закрытие предыдущей даты)."""
    day = allb["begin"].dt.normalize()
    g = allb.groupby(day)
    c1, lc, o1 = g["close"].first(), g["close"].last(), first_open(allb)
    prev = lc.shift(1)
    rv = rv_total(allb)
    n = np.log(c1 / prev) ** 2 - np.log(c1 / o1) ** 2
    ok = np.isfinite(o1) & np.isfinite(prev) & (o1 > 0) & (prev > 0)
    return pd.DataFrame({"rv": rv, "n": n, "i": rv - n, "ok": ok})


def n1_table(allb: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Таблица N1 по сессиям `days`: rv, n, i, ok, nbar, q (NaN, если нет N̄, RV ≤ 0 или I + N̄ ≤ 0)."""
    t = night_part(allb).reindex(days)
    t["ok"] = t["ok"].eq(True)
    t["nbar"] = nbar(t["n"].clip(lower=0.0))
    den = t["i"] + t["nbar"]
    good = (t["rv"] > 0) & (den > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["q"] = np.where(good, np.log(t["rv"]) - np.log(den), np.nan)
    return t


def rr_series(main: pd.DataFrame) -> pd.Series:
    """RR_d по барам основной сессии; день с негодным баром (H, L ≤ 0 или H < L) — NaN."""
    h, l = main["high"].to_numpy(float), main["low"].to_numpy(float)
    okb = np.isfinite(h) & np.isfinite(l) & (l > 0) & (h >= l)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(okb, np.log(h / np.where(l > 0, l, 1.0)) ** 2, np.nan)
    g = pd.Series(v).groupby(main["begin"].dt.normalize().to_numpy())
    s, bad = g.sum(), g.apply(lambda a: bool(np.isnan(a).any()))
    return (s / FOUR_LN2).where(~bad)


def rvc_series(main: pd.DataFrame) -> pd.Series:
    ir = DL.intraday_returns(main)
    return (ir["r"] ** 2).groupby(ir["date"]).sum()


def g2_table(main: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    rr, rvc = rr_series(main).reindex(days), rvc_series(main).reindex(days)
    good = (rr > 0) & (rvc > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame({"rr": rr, "rvc": rvc, "xG": np.where(good, np.log(rr / rvc), np.nan)})


def ticker_features(allb: pd.DataFrame, t: str) -> pd.DataFrame:
    """Признаки бумаги по сессиям: date, ticker, rv, n, i, ok, nbar, q, rr, rvc, xG."""
    main = DL.main_session(allb).sort_values("begin").reset_index(drop=True)
    days = session_days(main)
    f = pd.concat([n1_table(allb, days), g2_table(main, days)], axis=1)
    f.index.name = "date"
    return f.reset_index().assign(ticker=t)


def features(tickers=data.TICKERS, end: pd.Timestamp = pd.Timestamp("2021-12-31")) -> pd.DataFrame:
    """Склад признаков по бумагам, бары ≤ end (по умолчанию конец dev)."""
    parts = [ticker_features(read_bars(t, end), t) for t in tickers]
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
