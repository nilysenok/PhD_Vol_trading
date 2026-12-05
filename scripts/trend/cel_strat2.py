"""Т-004, Л20: правила круга 2 — выходы (скользящий стоп, время, частичный, канал), подтверждение (закрытия подряд, объём), вход на младшем ТФ по уровням
ЗАВЕРШЁННЫХ дней. Все точки круга 2 — только длинные. Состояние s[t] — позиция, удерживаемая ПОСЛЕ закрытия бара t (0 / 0,5 / 1); решение на баре t использует
только бары ≤ t (уровни старшего ТФ — по дням строго раньше дня бара).

Единый движок `_engine`: вход при `ent` (из нуля), базовый выход — `hold` ложно; дополнительные выходы — стоп (закрытие ниже наибольшего закрытия с входа − k × ATR),
время (T тактов часов `clock` после входа), канал `xexit`; частичный — половина позиции при прибыли k × ATR(на входе). После ДОПОЛНИТЕЛЬНОГО выхода новый вход
только после того, как условие входа хоть раз погасло («новый пробой / новый переворот»).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_strat as S  # noqa: E402

njit = S.njit


@njit(cache=True)
def _engine(ent, hold, xexit, c, atr, clock, stop_k, tmax, part_k):
    n = len(c)
    out = np.zeros(n)
    s = 0.0
    armed = True
    maxc = 0.0
    ec = 0.0
    eatr = 0.0
    eclk = 0.0
    parted = False
    for t in range(n):
        if s > 0.0:
            maxc = max(maxc, c[t])
            if not hold[t]:
                s = 0.0
            elif xexit[t] or (stop_k > 0.0 and c[t] < maxc - stop_k * atr[t]) or (tmax > 0.0 and clock[t] - eclk >= tmax):
                s = 0.0
                armed = False
            elif part_k > 0.0 and (not parted) and c[t] >= ec + part_k * eatr:
                s = 0.5
                parted = True
        elif ent[t] and armed:
            s = 1.0
            ec = c[t]
            eatr = atr[t]
            eclk = clock[t]
            maxc = c[t]
            parted = False
        if s == 0.0 and not ent[t]:
            armed = True
        out[t] = s
    return out


def run_engine(ent, hold, c, atr=None, clock=None, xexit=None, stop_k=0.0, tmax=0.0, part_k=0.0):
    n = len(c)
    z = np.zeros(n)
    return _engine(np.asarray(ent, np.bool_), np.asarray(hold, np.bool_), np.zeros(n, np.bool_) if xexit is None else np.asarray(xexit, np.bool_), np.asarray(c, float),
                   z if atr is None else np.nan_to_num(atr, nan=0.0), np.arange(n, dtype=float) if clock is None else np.asarray(clock, float),
                   float(stop_k), float(tmax), float(part_k))


def atr_of(b, n):
    """ATR(n) — простое среднее истинного диапазона (как в Supertrend круга 1); NaN, пока баров меньше n."""
    return pd.Series(S.true_range(b.h, b.l, b.c)).rolling(n).mean().values


@njit(cache=True)
def _streak_entry(c, lvl, cc):
    """Вход после cc закрытий подряд выше уровня первого пробоя (уровень фиксируется на первом закрытии выше максимума N баров)."""
    n = len(c)
    out = np.zeros(n, dtype=np.bool_)
    k = 0
    level = np.nan
    for t in range(n):
        if k > 0 and c[t] > level:
            k += 1
        elif c[t] > lvl[t]:
            k = 1
            level = lvl[t]
        else:
            k = 0
        out[t] = k >= cc
    return out


def s3_arrays(b, n, m, conf=1, vol=0.0):
    """S3: (ent, hold). conf — закрытий подряд; vol > 0 — объём бара пробоя выше vol × среднего объёма N предыдущих баров."""
    hi_n, lo_m = S.prev_max(b.h, n), S.prev_min(b.l, m)
    with np.errstate(invalid="ignore"):
        ent = _streak_entry(b.c, hi_n, conf) if conf > 1 else b.c > hi_n
        if vol > 0:
            avg = pd.Series(b.v).rolling(n).mean().shift(1).values
            ent = ent & (b.v > vol * avg)
        hold = ~(b.c < lo_m)
    return ent, hold


def s4_arrays(b, p, m, conf=1):
    d = S.supertrend_dir(b.h, b.l, b.c, p, m)
    up = d > 0
    ent = up.copy()
    for k in range(1, conf):                       # направление вверх держится conf баров подряд (включая текущий)
        sh = np.zeros_like(up)
        sh[k:] = up[:-k]
        ent &= sh
    return ent, up


def day_level(b, bd, kind, n):
    """Уровень по n ЗАВЕРШЁННЫМ дням (дневные бары бумаги `bd`) для каждого бара `b`: максимум high / минимум low за n дней строго раньше дня бара."""
    x = bd.h if kind == "max" else bd.l
    cm = (pd.Series(x).rolling(n).max() if kind == "max" else pd.Series(x).rolling(n).min()).values
    i = np.searchsorted(bd.days, b.day, side="left")
    out = np.full(len(b.c), np.nan)
    ok = i >= 1
    out[ok] = cm[i[ok] - 1]
    return out


def s3_mtf_arrays(b, bd, n, m):
    """F, S3: пробой проверяется по закрытиям младшего ТФ: выше максимума n завершённых дней; выход — закрытие ниже минимума m завершённых дней."""
    hi, lo = day_level(b, bd, "max", n), day_level(b, bd, "min", m)
    with np.errstate(invalid="ignore"):
        return b.c > hi, ~(b.c < lo)


@njit(cache=True)
def _st_bands(h, l, c, atr, period, mult):
    """Как `cel_strat._st_loop`, но возвращает ещё итоговые границы (fu, fl) каждого бара; до бара `period` — NaN."""
    n = len(c)
    d = np.zeros(n)
    fus = np.full(n, np.nan)
    fls = np.full(n, np.nan)
    if period >= n:
        return d, fus, fls
    bu = (h + l) / 2.0 + mult * atr
    bl = (h + l) / 2.0 - mult * atr
    fu = bu[period]
    fl = bl[period]
    d[period] = 1.0 if c[period] > bu[period] else -1.0
    fus[period] = fu
    fls[period] = fl
    for t in range(period + 1, n):
        if np.isnan(atr[t]):
            d[t] = d[t - 1]
            fus[t] = fu
            fls[t] = fl
            continue
        fu = bu[t] if (bu[t] < fu or c[t - 1] > fu) else fu
        fl = bl[t] if (bl[t] > fl or c[t - 1] < fl) else fl
        if d[t - 1] == 1.0:
            d[t] = -1.0 if c[t] < fl else 1.0
        else:
            d[t] = 1.0 if c[t] > fu else -1.0
        fus[t] = fu
        fls[t] = fl
    return d, fus, fls


@njit(cache=True)
def _st_intraday(c, fu, fl):
    """F, S4: переворот по закрытиям младшего ТФ против границ последнего завершённого дня: вверх — закрытие выше fu; вниз (в ноль) — ниже fl."""
    n = len(c)
    out = np.zeros(n)
    up = False
    for t in range(n):
        if np.isnan(fu[t]) or np.isnan(fl[t]):
            up = False
        elif up and c[t] < fl[t]:
            up = False
        elif (not up) and c[t] > fu[t]:
            up = True
        out[t] = 1.0 if up else 0.0
    return out


def s4_mtf_state(b, bd, p, m):
    """Состояние F для S4: полоса Supertrend(p, m) по завершённым дням, переворот — по закрытиям баров `b`."""
    _, fu, fl = _st_bands(bd.h, bd.l, bd.c, atr_of(bd, p), p, float(m))
    i = np.searchsorted(bd.days, b.day, side="left")
    ok = i >= 1
    bu, bl = np.full(len(b.c), np.nan), np.full(len(b.c), np.nan)
    bu[ok], bl[ok] = fu[i[ok] - 1], fl[i[ok] - 1]
    return _st_intraday(b.c, bu, bl)
