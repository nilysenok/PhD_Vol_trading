"""Т-004, Л23: правила круга 5 — V (двойной моментум с окном 63), W (смена стороны по состоянию рынка), X (в медвежьем состоянии — деньги). U и Y — отбор круга 4 (`cel_sel4`, M и Q).
Только прошлое: отбор — в первую сессию месяца по данным ДО предыдущей сессии включительно (`cel_sel4.before`); флаг рынка бара — по последнему ЗАВЕРШЁННОМУ дню строго раньше дня бара.

V: N сильнейших за 63 сессии; бумага берётся, только если её доходность за La сессий выше накопленной за те же даты ставки (как N круга 4, `cel_strat3.momentum_flags`);
   не прошедшая НЕ заменяется следующей — её доля 1/N остаётся в деньгах.
W: флаг рынка — закрытие IMOEX прошлого завершённого дня против SMA S (+1 выше, −1 ниже, 0 — SMA не определена или равенство → вне рынка). Бычий (+1): длинные позиции бумаги по
   сигналу базы (как у M) — для N сильнейших за 63 сессии; медвежий (−1): короткие позиции бумаги по КОРОТКОМУ сигналу той же базы с теми же параметрами (S3: закрытие ниже минимума N баров,
   выход — закрытие выше максимума M баров; S4: направление Supertrend вниз; машина состояний идёт непрерывно, маска не открывает позицию, а только пропускает сигнал) — для N слабейших
   за 63 сессии. Состав сильнейших и слабейших — в первую сессию месяца; смена флага внутри месяца меняет сторону со следующего бара. Веса 1/N (k = 17/N), на баре не более N бумаг: сумма |весов| ≤ 1.
X: как W, но в медвежьем состоянии — вне рынка (коротких нет).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_strat3 as S3  # noqa: E402

MOM = 63                         # окно относительного моментума V, W, X


def cached(cache, key, make):
    if cache is None:
        return make()
    if key not in cache:
        cache[key] = make()
    return cache[key]


def bottom_mask(score, n):
    """N бумаг с наименьшим счётом (равенство — по порядку списка); без истории (−inf) не отбирается."""
    return SEL4.top_mask(np.where(np.isfinite(score), -score, -np.inf), n)


def select_v(mk, pt, cache=None):
    """V: {месяц: булев вектор 17} — N сильнейших за 63 сессии, прошедшие абсолютный фильтр за La сессий; непрошедшая не заменяется."""
    flags = cached(cache, ("abs", pt.la), lambda: SEL4.abs_flags(mk, pt.la))
    return {key: SEL4.combine_abs(SEL4.mom_scores(mk, f, MOM), SEL4.abs_pass(mk, f, flags), pt.o("top")) for key, f in SEL4.first_sessions(mk.cal["D"], "M").items()}


def select_sides(mk, pt):
    """W, X: ({месяц: N сильнейших}, {месяц: N слабейших}) за 63 сессии по данным до прошлой сессии."""
    top, bot = {}, {}
    for key, f in SEL4.first_sessions(mk.cal["D"], "M").items():
        sc = SEL4.mom_scores(mk, f, MOM)
        top[key], bot[key] = SEL4.top_mask(sc, pt.o("top")), bottom_mask(sc, pt.o("top"))
    return top, bot


def market_flag(mk, b, s):
    """Флаг рынка баров b: IMOEX последнего завершённого дня строго раньше дня бара против SMA s (+1 / −1 / 0)."""
    return S3.prev_flag_idx(mk, b, s)


def side_allowed(sel, flag):
    """(длинная разрешена, короткая разрешена) по флагу рынка: длинная — только в бычьем; короткая — только в медвежьем и только у W (у X в медвежьем — деньги)."""
    return flag > 0, (flag < 0) & (sel == "W")


def short_states(mk, pt, cache=None):
    """Короткий сигнал базы {бумага: (+1 / −1 / 0 по барам)} — непрерывная машина состояний базы с короткими (`cel_strat3.base_state`); кэш по ключу базы."""
    key = ("short",) + R4.base_key(pt)
    return cached(cache, key, lambda: {t: S3.base_state(b, pt) for t, b in mk.bars[pt.tf].items()})


def sides_v(mk, pt, cache=None):
    """V: ({бумага: длинная часть позиции}, {бумага: короткая часть = нули}) без весов."""
    sel, st = select_v(mk, pt, cache), R4.states(mk, pt, cache)
    lg = {t: s * SEL4.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), "M") for t, s in st.items()}
    return lg, {t: np.zeros(len(s)) for t, s in st.items()}


def sides_ws(mk, pt, cache=None):
    """W, X: ({бумага: длинная часть ≥ 0}, {бумага: короткая часть ≤ 0}) без весов."""
    top, bot = select_sides(mk, pt)
    st, sh = R4.states(mk, pt, cache), short_states(mk, pt, cache)
    lg, sg = {}, {}
    for t, s in st.items():
        b, j = mk.bars[pt.tf][t], D.TICKERS.index(t)
        ok_l, ok_s = side_allowed(pt.sel, market_flag(mk, b, pt.sm))
        lg[t] = s * ok_l * SEL4.bar_mask(b, top, j, "M")
        sg[t] = -1.0 * ((sh[t] < 0) & ok_s & SEL4.bar_mask(b, bot, j, "M"))
    return lg, sg


def sides5(mk, pt, cache=None):
    """Длинная и короткая части позиции точки V, W, X по бумагам, с весами 1/N (k = 17/N к позиции; сумма |весов| ≤ 1)."""
    lg, sg = sides_v(mk, pt, cache) if pt.sel == "V" else sides_ws(mk, pt, cache)
    k = R2.weight_k(pt.o("top"), pt.wts)
    return {t: x * k for t, x in lg.items()}, {t: x * k for t, x in sg.items()}
