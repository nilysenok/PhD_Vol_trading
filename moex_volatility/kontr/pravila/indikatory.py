"""K13: индикаторы и привязка старшего таймфрейма к барам входа. Только причинные величины (бар t использует бары <= t).

SMA, σ (ddof=1, пол 1e-12), ATR (простая средняя TR) — как в коде диссертации `v4_c22a/strategies_walkforward.py`
(`calc_sma`, `calc_std`, `calc_atr`); ADX — тот же Уайлдер, что `calc_adx` (переписан на numba, сверен тестом).
`izvestnyj`: какой бар старшего ТФ известен на закрытии каждого бара входа (старший бар известен только после закрытия).
"""
import numpy as np
import pandas as pd
from numba import njit

PUSTO = -1


def sma(x, w):
    return pd.Series(x).rolling(w, min_periods=w).mean().values


def std(x, w):
    s = pd.Series(x).rolling(w).std(ddof=1).values
    return np.where(np.isnan(s) | (s < 1e-12), 1e-12, s)


def atr(h, l, c, w):
    tr = np.empty(len(c))
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return pd.Series(tr).rolling(w).mean().values


@njit(cache=True)
def _adx(high, low, close, period):
    n = len(close)
    out = np.full(n, np.nan)
    if n < period * 2 + 1:
        return out
    pdm = np.zeros(n)
    mdm = np.zeros(n)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    a_s = np.full(n, np.nan)
    p_s = np.full(n, np.nan)
    m_s = np.full(n, np.nan)
    a_s[period] = np.sum(tr[1:period + 1])
    p_s[period] = np.sum(pdm[1:period + 1])
    m_s[period] = np.sum(mdm[1:period + 1])
    for i in range(period + 1, n):
        a_s[i] = a_s[i - 1] - a_s[i - 1] / period + tr[i]
        p_s[i] = p_s[i - 1] - p_s[i - 1] / period + pdm[i]
        m_s[i] = m_s[i - 1] - m_s[i - 1] / period + mdm[i]
    dx = np.full(n, np.nan)
    for i in range(period, n):
        if a_s[i] > 1e-12:
            pdi = 100.0 * p_s[i] / a_s[i]
            mdi = 100.0 * m_s[i] / a_s[i]
        else:
            pdi = 0.0
            mdi = 0.0
        s = pdi + mdi
        dx[i] = 100.0 * abs(pdi - mdi) / s if s > 1e-12 else 0.0
    start = 2 * period
    if start < n:
        acc = 0.0
        for i in range(period, start + 1):
            acc += dx[i]
        out[start] = acc / (start - period + 1)
        for i in range(start + 1, n):
            if not np.isnan(dx[i]) and not np.isnan(out[i - 1]):
                out[i] = (out[i - 1] * (period - 1) + dx[i]) / period
    return out


def adx(h, l, c, w=14):
    return _adx(np.ascontiguousarray(h, dtype=np.float64), np.ascontiguousarray(l, dtype=np.float64),
                np.ascontiguousarray(c, dtype=np.float64), int(w))


def starty(df):
    """Начала баров, int64 (нс), по возрастанию; для 1d — полночь даты (бар дня нумеруется датой)."""
    t = pd.to_datetime(df["datetime"])
    return t.values.astype("datetime64[ns]").astype(np.int64)


def izvestnyj(start_vh, start_sg):
    """Для каждого бара входа i: (idx, zav).

    J(i) — старший бар, внутри которого начался бар входа i (начала старших баров start_sg). Старший бар J закрывается на закрытии
    последнего бара входа внутри него. idx[i] = J(i), если i — последний бар входа внутри J(i), иначе J(i) − 1 (J(i) ещё не закрыт);
    -1 — старших баров ещё нет. zav[i] — True, если на закрытии бара входа i закрывается старший бар (событие «бар закрыт» видно ровно один раз).
    Если таймфреймы совпадают, idx[i] = i и zav всегда True.
    """
    j = np.searchsorted(start_sg, start_vh, side="right") - 1
    n = len(start_vh)
    posl = np.ones(n, dtype=bool)
    posl[:-1] = j[1:] != j[:-1]
    idx = np.where(posl, j, j - 1)
    idx = np.where(idx < 0, PUSTO, idx)
    return idx.astype(np.int64), posl


def izvestnyj_den(start_vh, start_sg):
    """K14, исправление T2: (idx, zav) для дневного старшего ряда и бара входа младше дня.

    Дневной бар файла диссертации включает вечернюю сессию, поэтому он считается известным только с первого бара входа следующего
    торгового дня, при любых сессиях: idx[i] — последний дневной бар, начавшийся строго раньше даты бара входа i (-1 — таких нет).
    zav[i] — True на первом баре входа, где этот дневной бар стал виден (событие «бар закрыт» видно ровно один раз).
    """
    sutki = 86_400_000_000_000
    nachalo_dnya = (np.asarray(start_vh, dtype=np.int64) // sutki) * sutki
    idx = np.searchsorted(start_sg, nachalo_dnya, side="left") - 1
    zav = np.ones(len(idx), dtype=bool)
    zav[1:] = idx[1:] != idx[:-1]
    return np.where(idx < 0, PUSTO, idx).astype(np.int64), zav


def vzyat(x, idx, fill):
    """x[idx] с заполнением fill там, где idx == PUSTO (x — массив старшего ТФ)."""
    x = np.asarray(x)
    out = np.where(idx >= 0, x[np.maximum(idx, 0)], fill)
    return out


def sobytie(x, idx, zav):
    """Событие старшего бара (bool): видно только на закрытии бара входа, где старший бар закрылся."""
    x = np.asarray(x, dtype=bool)
    return np.where((idx >= 0) & zav, x[np.maximum(idx, 0)], False)


def sdvig(x, k, fill):
    """x[t−k] (k >= 0) с заполнением fill в первых k позициях."""
    x = np.asarray(x)
    out = np.full_like(x, fill)
    if k == 0:
        return x.copy()
    out[k:] = x[:-k]
    return out
