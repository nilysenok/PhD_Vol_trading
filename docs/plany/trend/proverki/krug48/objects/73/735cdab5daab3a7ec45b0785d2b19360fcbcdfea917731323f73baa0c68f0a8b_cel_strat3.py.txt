"""Т-004, Л21: правила круга 3 — короткие только в медвежьем рынке (I), абсолютный моментум против ставки (J), J+I.

Состояние s[t] — позиция после закрытия бара t; решение по барам ≤ t и по флагам ПРОШЛОГО завершённого дня.
- Медвежий рынок: закрытие IMOEX прошлого завершённого дня ниже SMA 200 (Ib); для Ibb ещё и закрытие бумаги прошлого завершённого дня ниже её SMA 200 (дневные бары из часовых).
  SMA не определена (меньше 200 дней) — медвежьим не считается. Длинные — без фильтра; короткие — маска на сигнал «короткая» базовой точки (S3: пробой вниз канала N;
  S4: направление вниз): сигнал при выключенном флаге позицию не открывает.
- Моментум (J): сессии бумаги по дневным барам из часовых. Для бара дня D последняя ЗАВЕРШЁННАЯ сессия i — последняя строго раньше D. Доходность окна = C[i]/C[i−L] − 1; накопленная
  ставка за те же даты = Π(1 + ставка(d)/365) − 1 по календарным дням d ∈ (дата[i−L], дата[i]], ставка(d) — действовавшая на день d (ряд, продлённый вперёд, без заглядывания).
  Длинная разрешена, если доходность окна > накопленной ставки; у J+I короткая — если медвежий рынок (Ib) и доходность окна < 0. Нет L сессий истории — не разрешено.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_strat as S  # noqa: E402

SMA = 200


def prev_flag_idx(mk, b, sma=SMA):
    """Флаг IMOEX (+1 выше SMA, −1 ниже, 0 не определён) на последний завершённый день строго раньше дня бара — для любого таймфрейма."""
    dates, close = mk.ref["idx"]
    return D.asof_flag(dates, D.day_flags(dates, close, sma), b.day, True)


def prev_flag_own(mk, t, b, sma=SMA):
    """То же для бумаги t по её дневным закрытиям (из часовых)."""
    dates, close = mk.ref["own"][t]
    return D.asof_flag(dates, D.day_flags(dates, close, sma), b.day, True)


def bear_ok(fm, fo=None):
    """Короткая разрешена: индекс ниже SMA (флаг −1) и, если задан флаг бумаги, она тоже ниже."""
    ok = fm < 0
    return ok if fo is None else ok & (fo < 0)


def last_done(days, bar_day):
    """Индекс последней сессии строго раньше дня бара (−1 — нет)."""
    return np.searchsorted(days, bar_day, side="left") - 1


def _cum_log_rate(rate):
    """Накопленный логарифм (1 + ставка/365) по календарным дням ряда ставки; значение на день d — ставка, действовавшая в день d."""
    return np.cumsum(np.log1p(rate.values / 365.0)), rate.index.values.astype("datetime64[D]")


def acc_rate(rate, d0, d1):
    """Накопленная ставка за календарные дни (d0, d1]: массивы дат d0, d1 (datetime64[D]); NaN, если ряд ставки не покрывает окно."""
    cl, rd = _cum_log_rate(rate)
    i0, i1 = np.searchsorted(rd, d0, side="left"), np.searchsorted(rd, d1, side="left")
    ok = (i0 < len(rd)) & (i1 < len(rd))
    out = np.full(len(d0), np.nan)
    out[ok] = np.expm1(cl[i1[ok]] - cl[i0[ok]])
    return out


def momentum_flags(mk, t, L):
    """По сессиям бумаги t: (доходность окна > накопленной ставки, доходность окна < 0). Значение сессии i — по закрытиям до сессии i включительно."""
    bd = mk.bars["D"][t]
    n = len(bd.c)
    up, neg = np.zeros(n, bool), np.zeros(n, bool)
    if n <= L:
        return up, neg
    ret = bd.c[L:] / bd.c[:-L] - 1.0
    acc = acc_rate(mk.rate, bd.days[:-L], bd.days[L:])
    with np.errstate(invalid="ignore"):
        up[L:] = ret > acc
        neg[L:] = ret < 0.0
    return up, neg


def bar_momentum(mk, t, b, L):
    """Разрешения моментума для баров b бумаги t по последней завершённой сессии строго раньше дня бара."""
    up, neg = momentum_flags(mk, t, L)
    i = last_done(mk.bars["D"][t].days, b.day)
    ok = i >= 0
    ou, on = np.zeros(len(b.c), bool), np.zeros(len(b.c), bool)
    ou[ok], on[ok] = up[i[ok]], neg[i[ok]]
    return ou, on


def base_state(b, pt):
    """Сигнал базовой точки с коротким (+1 / −1 / 0) без фильтров: S3 — Дончиан с шортом, S4 — направление Supertrend."""
    if pt.strat == "S3":
        return S.donchian_state(b.h, b.l, b.c, pt.a, pt.m_exit, True)
    return S.supertrend_dir(b.h, b.l, b.c, pt.a, pt.b)


def state_rule(mk, pt, t):
    """Позиция (−1 / 0 / +1) бумаги t после закрытия каждого бара для правил I, J, JI."""
    b = mk.bars[pt.tf][t]
    st = base_state(b, pt)
    long_, short_ = st > 0, st < 0
    if pt.rule in ("J", "JI"):
        up, neg = bar_momentum(mk, t, b, pt.lb)
        long_ = long_ & up
        short_ = short_ & neg
    if pt.rule == "J":
        return long_.astype(float)
    fm = prev_flag_idx(mk, b, pt.sma)
    fo = prev_flag_own(mk, t, b, pt.sma) if pt.ib == "bb" else None
    return long_.astype(float) - (short_ & bear_ok(fm, fo)).astype(float)
