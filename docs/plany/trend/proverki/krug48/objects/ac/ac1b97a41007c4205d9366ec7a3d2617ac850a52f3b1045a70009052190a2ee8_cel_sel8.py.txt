"""Т-005, Л28: правила круга 8 (CEL_KARTOCHKA.md, «Круг 8») — состояния бумаги базы BC, BD, BE, BF. Только прошлое: решение на закрытии бара t использует бары ≤ t; отбор месяца — в первую
сессию месяца по данным ДО предыдущей сессии (`cel_sel4`).

BC (иные базы S4): Supertrend с расчётом ATR (W — сглаживание Уайлдера: ATR[p−1] = среднее первых p истинных диапазонов, далее ATR[t] = (ATR[t−1]·(p−1) + TR[t])/p; S — простое среднее TR за p баров
    (как в коде диссертации и в кругах 1–7); M — медиана TR за p баров) и центром полосы (hl2 — (high + low)/2 бара; med — скользящая медиана (high + low)/2 за p баров, бар t входит).
BD (пробой после сжатия): S3 — пробой канала N принимается, если ширина канала ((max high − min low) за N баров, оканчивающихся баром ПЕРЕД пробоем) / закрытие бара перед пробоем не выше квантили q
    своих значений по барам 252 ПРЕДЫДУЩИХ сессий (сессия бара не входит); S4 — переворот вверх принимается, если ATR(p)/закрытие бара переворота не выше той же квантили своих значений;
    не принятый переворот — вне рынка до следующего переворота вверх. Квантиль — по значениям всех баров окна (при меньшей истории окно усекается до имеющегося, но не короче MIN_HIST сессий).
BE (вход только на событии под отбором): позиция бумаги в отборе открывается только событием, случившимся не раньше первого бара месяца включения (S3 — закрытие выше максимума N предыдущих баров;
    S4 — переворот вверх); «уже в тренде» на момент включения позицию не открывает; бумага, остающаяся в отборе, позицию сохраняет; вне отбора — вне рынка.
BF (подтверждение друг другом, часовые основы): S3c — вход по пробою канала, только если направление Supertrend вверх на том же закрытом баре; S4c — длинная при направлении вверх, вход — только
    когда закрытие выше середины канала Дончиана N; выход x1 — по своему правилу, x2 — по своему либо по правилу подтверждающей основы.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402

njit = S.njit
SESSIONS = 252                 # окно квантили BD: предыдущие сессии
MIN_HIST = 63                  # меньше предыдущих сессий — квантиль не определена (вход не принимается)


# ───────────── BC ─────────────
@njit(cache=True)
def _wilder(tr, p):
    n = len(tr)
    out = np.full(n, np.nan)
    if n < p:
        return out
    a = tr[:p].mean()
    out[p - 1] = a
    for t in range(p, n):
        a = (a * (p - 1) + tr[t]) / p
        out[t] = a
    return out


def atr_of(b, p, kind):
    """ATR(p) баров b: W — Уайлдер, S — простое среднее TR, M — медиана TR; NaN, пока баров меньше p."""
    tr = S.true_range(b.h, b.l, b.c)
    if kind == "W":
        return _wilder(tr, p)
    r = pd.Series(tr).rolling(p)
    return (r.mean() if kind == "S" else r.median()).values


def center_of(b, p, kind):
    """Центр полосы: hl2 — (high + low)/2; med — скользящая медиана hl2 за p баров (бар t входит)."""
    hl2 = (b.h + b.l) / 2.0
    return hl2 if kind == "hl2" else pd.Series(hl2).rolling(p).median().values


@njit(cache=True)
def _st_center(center, c, atr, period, mult):
    """Как `cel_strat._st_loop`, но центр полосы задан массивом."""
    n = len(c)
    d = np.zeros(n)
    if period >= n:
        return d
    bu = center + mult * atr
    bl = center - mult * atr
    fu = bu[period]
    fl = bl[period]
    d[period] = 1.0 if c[period] > bu[period] else -1.0
    for t in range(period + 1, n):
        if np.isnan(atr[t]) or np.isnan(center[t]):
            d[t] = d[t - 1]
            continue
        fu = bu[t] if (bu[t] < fu or c[t - 1] > fu) else fu
        fl = bl[t] if (bl[t] > fl or c[t - 1] < fl) else fl
        if d[t - 1] == 1.0:
            d[t] = -1.0 if c[t] < fl else 1.0
        else:
            d[t] = 1.0 if c[t] > fu else -1.0
    return d


def st_dir(b, p, m, atr_kind="S", ctr_kind="hl2"):
    """Направление Supertrend (+1 / −1; 0 до бара p) с выбранным расчётом ATR и центра; S·hl2 = `cel_strat.supertrend_dir`."""
    return _st_center(center_of(b, p, ctr_kind), b.c, atr_of(b, p, atr_kind), p, float(m)).astype(np.int8)


def state_bc(b, p, m, atr_kind, ctr_kind):
    return (st_dir(b, p, m, atr_kind, ctr_kind) > 0).astype(float)


# ───────────── BD ─────────────
def session_quantiles(values, didx, qs, window=SESSIONS, min_hist=MIN_HIST, include_current=False):
    """Квантили qs значений баров за `window` ПРЕДЫДУЩИХ сессий для каждого бара: массив (len(qs), баров). Сессия бара не входит (`include_current` — только для мутанта теста);
    предыдущих сессий меньше min_hist — NaN. didx — номер сессии бара (по возрастанию), NaN значений пропускаются."""
    didx = np.asarray(didx)
    nd = int(didx.max()) + 1 if len(didx) else 0
    out_d = np.full((len(qs), nd), np.nan)
    for d in range(min_hist, nd):
        lo = np.searchsorted(didx, d - window, side="left")
        hi = np.searchsorted(didx, d + (1 if include_current else 0), side="left")
        v = values[lo:hi]
        v = v[~np.isnan(v)]
        if len(v):
            out_d[:, d] = np.quantile(v, qs)
    return out_d[:, didx]


def width_ratio(b, n):
    """Ширина канала N баров, оканчивающихся баром ПЕРЕД текущим, / закрытие бара перед текущим (то, что видно при пробое на баре t)."""
    prev_c = np.r_[np.nan, b.c[:-1]]
    return (S.prev_max(b.h, n) - S.prev_min(b.l, n)) / prev_c


def state_bd_s3(b, n, m, q, thr=None):
    """S3 BD: движок основы со входом, разрешённым только при ширине канала не выше квантили q (thr — готовый порог по барам, иначе считается)."""
    if thr is None:
        thr = session_quantiles(width_ratio(b, n), b.didx, [q])[0]
    with np.errstate(invalid="ignore"):
        ent = (b.c > S.prev_max(b.h, n)) & (width_ratio(b, n) <= thr)
        hold = ~(b.c < S.prev_min(b.l, m))
    return S2.run_engine(ent, hold, b.c)


@njit(cache=True)
def _latch(d, accept):
    n = len(d)
    out = np.zeros(n)
    s = 0.0
    for t in range(n):
        if d[t] <= 0:
            s = 0.0
        elif accept[t]:
            s = 1.0
        out[t] = s
    return out


def state_bd_s4(b, p, m, q, thr=None):
    """S4 BD: длинная после переворота вверх, принятого по ATR(p)/закрытие ≤ квантили q; пока направление вверх, состояние держится; не принятый переворот — вне рынка до следующего."""
    d = S.supertrend_dir(b.h, b.l, b.c, p, m)
    ratio = atr_of(b, p, "S") / b.c
    if thr is None:
        thr = session_quantiles(ratio, b.didx, [q])[0]
    flip = (d > 0) & (np.r_[0, d[:-1]] <= 0)
    with np.errstate(invalid="ignore"):
        accept = flip & (ratio <= thr)
    return _latch(d.astype(float), accept)


# ───────────── BE ─────────────
@njit(cache=True)
def _event_run(ent, hold, mask):
    """Состояние бумаги под отбором: вне отбора — 0 (и забывает позицию); в отборе вход из нуля по ent (событие), выход при hold ложно (на баре выхода повторного входа нет)."""
    n = len(ent)
    out = np.zeros(n)
    s = 0.0
    for t in range(n):
        if not mask[t]:
            s = 0.0
        elif s > 0.0:
            if not hold[t]:
                s = 0.0
        elif ent[t]:
            s = 1.0
        out[t] = s
    return out


def state_be(b, strat, a, bb, mask):
    """BE: события основы (S3: закрытие выше максимума a баров, выход — закрытие ниже минимума M баров; S4: переворот вверх, выход — направление вниз) только внутри маски отбора."""
    with np.errstate(invalid="ignore"):
        if strat == "S3":
            m_exit = a if bb == 1 else a // 2
            ent, hold = b.c > S.prev_max(b.h, a), ~(b.c < S.prev_min(b.l, m_exit))
        else:
            up = S.supertrend_dir(b.h, b.l, b.c, a, bb) > 0
            ent, hold = up & ~np.r_[False, up[:-1]], up
    return _event_run(np.asarray(ent, np.bool_), np.asarray(hold, np.bool_), np.asarray(mask, np.bool_))


# ───────────── BF ─────────────
def state_bf_s3(b, n, m_exit, st_p, st_m, x):
    """S3c: вход — пробой канала n при направлении Supertrend(st_p, st_m) вверх на том же баре; выход x1 — закрытие ниже минимума m_exit баров, x2 — либо направление Supertrend вниз."""
    up = S.supertrend_dir(b.h, b.l, b.c, st_p, st_m) > 0
    with np.errstate(invalid="ignore"):
        ent = (b.c > S.prev_max(b.h, n)) & up
        hold = ~(b.c < S.prev_min(b.l, m_exit))
    return S2.run_engine(ent, hold & up if x == 2 else hold, b.c)


def state_bf_s4(b, p, m, n, x):
    """S4c: длинная при направлении вверх; вход только при закрытии выше середины канала n; выход x1 — направление вниз, x2 — либо закрытие ниже минимума n баров."""
    up = S.supertrend_dir(b.h, b.l, b.c, p, m) > 0
    lo = S.prev_min(b.l, n)
    with np.errstate(invalid="ignore"):
        ent = up & (b.c > (S.prev_max(b.h, n) + lo) / 2.0)
        hold = up & ~(b.c < lo) if x == 2 else up
    return S2.run_engine(ent, hold, b.c)
