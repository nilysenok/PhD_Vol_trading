"""Р5-C5H22: ступени Z2, Z2t (рыночный якорь сжатия; карточка `C5_CARD_h22.md`, ступень S2; решения — `GATES_H22.md`).

- `mkt_series` — M_t: среднее ln y строк с t⁺ = t, не меньше MIN_TICK бумаг (бумага без строки дня не заполняется, Д4);
- `har_features` — признаки HAR(1, 5, 22) на дату d: средние последних 1 / 5 / 22 значений M до d включительно;
- `mhat_walk` — ln M̂_{d,22}: МНК по закрытым датам шага (цель — среднее ln y закрытых строк даты; ≥ MIN_POOL дат), помесячно; NaN, пока не определён;
- `z2_walk` — якорь ā^M_{i,d} = r̄_{i,d} + ln M̂, r̄ — расширяющееся среднее (lf − ln M̂) бумаги (≥ MIN_ANCH значений), далее как у Z1 (`h22_core.shrink_walk`); без M̂ — `fb` (Z1);
- `z2t_walk` — контроль: ln M̂ сдвинут на SHIFT сессий общего календаря, один для всех бумаг, без переноса; первые SHIFT дат — `fb`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import h22_core as C

MIN_TICK, LAGS, SHIFT = 12, (1, 5, 22), 252


def mkt_series(fr, min_t: int = MIN_TICK) -> pd.Series:
    d = pd.DataFrame({"tp": fr["tp"].to_numpy(), "t": fr["ticker"].to_numpy(), "ly": np.log(fr["y"].to_numpy(float))}).groupby("tp")
    m, n = d["ly"].mean(), d["t"].nunique()
    return m[n >= min_t].sort_index()


def har_features(fr, M: pd.Series) -> np.ndarray:
    """(n_строк, 3): признаки на дату строки; NaN, если на дату нет M или в ряду меньше k значений."""
    idx, cs = M.index.to_numpy("datetime64[ns]"), np.r_[0.0, np.cumsum(M.to_numpy(float))]
    d = fr["date"].to_numpy("datetime64[ns]")
    pos = np.searchsorted(idx, d, side="right")
    have = (pos > 0) & (idx[np.maximum(pos - 1, 0)] == d)
    X = np.full((len(fr), 3), np.nan)
    for j, k in enumerate(LAGS):
        ok = have & (pos >= k)
        X[ok, j] = (cs[pos[ok]] - cs[pos[ok] - k]) / k
    return X


def train_pairs(fr, tr: np.ndarray, X: np.ndarray) -> tuple:
    """Датовые пары обучения (признаки даты, среднее ln y строк даты) по строкам tr; дат с < MIN_TICK бумаг и без признаков нет."""
    df = pd.DataFrame({"d": fr["date"].to_numpy()[tr], "ly": np.log(fr["y"].to_numpy(float)[tr]), "r": tr}).groupby("d")
    t, n, r0 = df["ly"].mean().to_numpy(), df["ly"].size().to_numpy(), df["r"].first().to_numpy()
    keep = (n >= MIN_TICK) & np.isfinite(X[r0]).all(axis=1)
    return X[r0][keep], t[keep]


def fit_har(Xd: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.c_[np.ones(len(t)), Xd], t, rcond=None)[0]


def mhat_walk(fr, steps) -> tuple:
    """-> (ln M̂ по строкам кадра, NaN где не определён; журнал: число дат обучения)."""
    X, out, log = har_features(fr, mkt_series(fr)), np.full(len(fr), np.nan), []
    for st in steps:
        Xd, t = train_pairs(fr, C.closed(fr, st.train, st.test), X)
        log.append({"n_dates": int(len(t))})
        if len(t) < C.MIN_POOL:
            continue
        b, te = fit_har(Xd, t), st.test
        ok = np.isfinite(X[te]).all(axis=1)
        out[te[ok]] = b[0] + (X[te[ok]] * b[1:]).sum(axis=1)
    return out, log


def z2_walk(fr, steps, lf: np.ndarray, mhat: np.ndarray, fb: np.ndarray):
    rb = C.expanding_mean(fr, lf - mhat, C.MIN_ANCH)
    a = rb + mhat
    return C.shrink_walk(fr, steps, lf, a, lf - a, fb)


def shift_mhat(fr, mhat: np.ndarray, k: int = SHIFT) -> np.ndarray:
    """ln M̂ на дату i − k общего календаря кадра (одно значение на дату, без переноса с конца ряда); первые k дат — NaN."""
    d = fr["date"].to_numpy("datetime64[ns]")
    u = np.unique(d)
    v = pd.Series(mhat).groupby(d).first().reindex(u).to_numpy(float)
    sh = np.full(len(u), np.nan)
    sh[k:] = v[:len(u) - k] if k < len(u) else sh[k:]
    return sh[np.searchsorted(u, d)]


def z2t_walk(fr, steps, lf: np.ndarray, mhat: np.ndarray, fb: np.ndarray):
    return z2_walk(fr, steps, lf, shift_mhat(fr, mhat), fb)
