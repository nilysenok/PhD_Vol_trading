"""Т-004, Л19: правила S3 (Дончиан) и S4 (Supertrend), сигнал по закрытию бара t только по барам ≤ t, фильтр SMA 200.

`signal` возвращает состояние на закрытии каждого бара: +1 длинная, −1 короткая, 0 вне рынка. Исполнение (close / next) — в `cel_metr`.
S3: вход в длинную — закрытие выше максимума high за N ПРЕДЫДУЩИХ баров; в короткую (если разрешена) — ниже минимума low за N предыдущих;
выход из длинной — закрытие ниже минимума low за M предыдущих; из короткой — выше максимума high за M предыдущих.
S4: classic Supertrend — середина (high + low)/2 ± m × ATR(p) (ATR — простое среднее истинного диапазона), перенос границ и переворот как в
`moex_volatility/scripts/strategies_rolling_calib_v2.py: calc_supertrend`; длинная при направлении вверх, короткая — вниз.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                                       # без numba — тот же код на Python (медленнее)
    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]


def prev_max(x, w):
    """Максимум x за w ПРЕДЫДУЩИХ баров (сам бар не входит): NaN, пока баров меньше w."""
    return pd.Series(x).rolling(w).max().shift(1).values


def prev_min(x, w):
    return pd.Series(x).rolling(w).min().shift(1).values


@njit(cache=True)
def _donch_loop(c, hi_n, lo_n, hi_m, lo_m, shorts):
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    s = 0
    for t in range(n):
        if np.isnan(hi_n[t]) or np.isnan(hi_m[t]):
            out[t] = 0
            continue
        up = c[t] > hi_n[t]
        dn = c[t] < lo_n[t]
        if s == 1:
            if dn and shorts:
                s = -1
            elif c[t] < lo_m[t]:
                s = 0
        elif s == -1:
            if up:
                s = 1
            elif c[t] > hi_m[t]:
                s = 0
        else:
            if up:
                s = 1
            elif dn and shorts:
                s = -1
        out[t] = s
    return out


def donchian_state(h, l, c, n, m, shorts):
    return _donch_loop(c, prev_max(h, n), prev_min(l, n), prev_max(h, m), prev_min(l, m), bool(shorts))


def true_range(h, l, c):
    tr = np.empty(len(c))
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return tr


@njit(cache=True)
def _st_loop(h, l, c, atr, period, mult):
    n = len(c)
    d = np.zeros(n)
    if period >= n:
        return d
    bu = (h + l) / 2.0 + mult * atr
    bl = (h + l) / 2.0 - mult * atr
    fu = bu[period]
    fl = bl[period]
    d[period] = 1.0 if c[period] > bu[period] else -1.0
    for t in range(period + 1, n):
        if np.isnan(atr[t]):
            d[t] = d[t - 1]
            continue
        fu = bu[t] if (bu[t] < fu or c[t - 1] > fu) else fu
        fl = bl[t] if (bl[t] > fl or c[t - 1] < fl) else fl
        if d[t - 1] == 1.0:
            d[t] = -1.0 if c[t] < fl else 1.0
        else:
            d[t] = 1.0 if c[t] > fu else -1.0
    return d


def supertrend_dir(h, l, c, p, m):
    atr = pd.Series(true_range(h, l, c)).rolling(p).mean().values
    return _st_loop(h, l, c, atr, p, float(m)).astype(np.int8)


def apply_filter(state, flag):
    """Фильтр: длинная разрешена при флаге +1 (закрытие дня выше SMA 200), короткая — при −1; флаг 0 (SMA не определена) — вне рынка."""
    return np.where((state > 0) & (flag > 0), 1, np.where((state < 0) & (flag < 0), -1, 0)).astype(np.int8)


def signal(b, pt, cache=None):
    """Состояние точки `pt` на закрытии каждого бара `b` (cel_dannye.Bars)."""
    if pt.strat == "S3":
        key = (id(b), pt.a, pt.m_exit, pt.shorts)
        st = cache.get(key) if cache is not None else None
        if st is None:
            st = donchian_state(b.h, b.l, b.c, pt.a, pt.m_exit, pt.shorts)
            if cache is not None:
                cache[key] = st
    else:
        key = (id(b), pt.a, pt.b)
        d = cache.get(key) if cache is not None else None
        if d is None:
            d = supertrend_dir(b.h, b.l, b.c, pt.a, pt.b)
            if cache is not None:
                cache[key] = d
        st = d if pt.shorts else np.maximum(d, 0).astype(np.int8)
    if pt.filt == "f0":
        return st
    return apply_filter(st, b.fown if pt.filt == "own" else b.fmkt)
