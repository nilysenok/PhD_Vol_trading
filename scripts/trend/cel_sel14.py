"""Т-009, Л42: правила круга 14 (CEL_KARTOCHKA.md, «Т-009 … круг 14», объявлен 07.12.2026 до счёта) — S4 на основе B4x = H4 p40 m3 с фильтром `mf100e` / `mf100e50`: окно ранга R и окно абсолютного условия A
(`dmRaA`), пауза после убыточного выхода `cdC`, веса мест, обратные волатильности (`wiv63`, `wiv126`), канал Дончиана H1 как второй сигнал `uDN`, число мест n и пересмотр отбора раз в неделю / раз в две недели,
доля неполного входа `mfLeF`. S3 (HG) — `cel_sel13` (`ntT_g`). Только прошлое: ранг, абсолютное условие, σ — по данным ДО первой сессии периода (последняя ЗАВЕРШЁННАЯ сессия строго раньше нее); индекс — прошлая
сессия (`cel_sel12.flag_of`); состояние s[t] — позиция после закрытия бара t. Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение в самом счёте позиций.

dmRaA. Ранг — log(C[i]/C[i−R]) по 17 бумагам; места — первые n по рангу; бумага проходит, только если её доходность за A сессий выше накопленной за те же даты ставки (`cel_sel4.abs_flags`); непрошедшая НЕ заменяется.
cdC. Выход состояния с убытком (закрытие бара выхода ниже закрытия бара входа) запрещает новый вход в эту бумагу, пока от сессии выхода не прошло C сессий (C считается от выхода, не от входа); по истечении
  паузы вход разрешён, если состояние всё ещё длинное (прочтение карточки); пауза действует на состояние полосы ДО фильтра рынка. Выход с прибылью (закрытие не ниже входа) паузы не даёт.
  «Отменённый паузой вход» — бар, на котором полоса перевернулась вверх в паузе (`pause_blocked`).
wivW. Веса мест ∝ 1/σ (σ — std (ddof = 1) дневных log-доходностей закрытия за W сессий до первой сессии периода) среди n бумаг ранга (бумага без σ не участвует); сумма весов n бумаг = 1; бумага без
  прохождения абсолютного условия или без сигнала — свободное место, в деньгах (прочтение карточки: нормировка по n бумагам ранга, а не по прошедшим); пересчёт в день пересмотра отбора.
uDN. Бумага длинная, если длинное состояние полосы (с фильтром `mfLe`: на входе индекс выше средней) ЛИБО длинное состояние канала Дончиана H1 (вход по закрытию выше максимума N предыдущих часовых баров,
  выход по закрытию ниже минимума N баров), снятое на закрытиях баров H4 (последний часовой бар блока H4) и тоже с фильтром на входе; при `mf100e50` — вход по любому сигналу при индексе ниже средней с весом × 0,5.
Пересмотр W — первая сессия недели (ISO, с понедельника), B — первая сессия каждой второй недели (ключ — номер недели от 1970 // 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402

njit = S.njit


# ───────────── периоды пересмотра ─────────────
def period_key14(days, per):
    """Ключ периода по дням: `M`, `W` — как `cel_sel4.period_key`; `B` — пара календарных недель (номер ISO-недели от 1970 // 2)."""
    if per != "B":
        return SEL4.period_key(days, per)
    return SEL4.period_key(days, "W") // 2


def first_sessions14(cal, per):
    """{ключ периода: первая сессия периода} по календарю дней."""
    k = period_key14(cal, per)
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], cal[first]))


# ───────────── ранги, абсолютное условие, веса ─────────────
def month_ranks14(mk, pt, grid):
    """(order [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17], веса [периодов × 17] (при `pt.iv`; иначе нули)): ранг — доходность за `pt.rw` сессий в первую сессию периода `pt.per` по данным до
    неё; ok — условие `dmRaA` (доходность за `pt.la` сессий выше накопленной ставки; непрошедшая не заменяется); веса `wiv` — ∝ 1/σ среди первых n по рангу."""
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(period_key14(days, pt.per), return_inverse=True)
    first = first_sessions14(mk.cal["D"], pt.per)
    n = pt.o("top")
    order, ok, w = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool), np.zeros((len(mon), M.NT))
    flags = SEL4.abs_flags(mk, pt.la)
    for i, key in enumerate(mon):
        if key in first:
            sc = SEL4.mom_scores(mk, first[key], pt.rw)
            o = np.argsort(-sc, kind="stable")
            o = o[np.isfinite(sc[o])]
            order[i, :len(o)] = o
            ok[i] = SEL4.abs_pass(mk, first[key], flags)
            if pt.iv:
                sel = np.zeros(M.NT, bool)
                sel[o[:n]] = True
                w[i] = S11.iv_vector(S11.sigma_scores(mk, first[key], pt.iv), sel)
    return order, inv.astype(np.int64), ok, w


# ───────────── пауза после убыточного выхода ─────────────
@njit(cache=True)
def _cd_loop(up, c, clock, cmax):
    n = len(c)
    out, blocked = np.zeros(n), np.zeros(n, np.bool_)
    s, ec, xc, loss, prev = 0.0, 0.0, 0.0, False, False
    for t in range(n):
        if s > 0.0:
            if not up[t]:
                s = 0.0
                loss, xc = c[t] < ec, clock[t]
        elif up[t]:
            if loss and clock[t] - xc < cmax:
                blocked[t] = not prev
            else:
                s, ec, loss = 1.0, c[t], False
        prev = up[t]
        out[t] = s
    return out, blocked


def cd_state(b, up, cmax):
    """(состояние с паузой `cdC`, бары, на которых вход отменён паузой): `up` — состояние полосы по барам, cmax — пауза в сессиях от сессии убыточного выхода."""
    return _cd_loop(np.asarray(up, np.bool_), np.asarray(b.c, float), S11.session_clock(b), float(cmax))


def pause_blocked(mk, pt, cache=None):
    """{бумага: (дни баров, булев массив «вход отменён паузой»)} по состоянию полосы точки (до фильтра рынка)."""
    st = R4.states(mk, pt, cache)
    return {t: (mk.bars[pt.tf][t].day, cd_state(mk.bars[pt.tf][t], s > 0, pt.cd)[1]) for t, s in st.items()}


# ───────────── канал Дончиана как второй сигнал ─────────────
def donchian_on(mk, pt, t, b):
    """Состояние канала H1 (N = M = pt.dn) бумаги t на барах b точки: значение на последнем часовом баре каждого бара b."""
    h1 = mk.bars["H1"][t]
    with np.errstate(invalid="ignore"):
        ent, hold = S2.s3_arrays(h1, pt.dn, pt.dn)
    return S2.run_engine(ent, hold, h1.c)[S11.last_lo_of_hi(h1, b, pt.tf)]


def bar_states14(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель веса по барам)}: полоса точки (`cel_run4.states`), пауза `cd`, фильтр `mf` (режим `e`), канал `dn` (под тем же фильтром; при `e5` — объединение до входа),
    неполный вход `e5`."""
    base, out = R4.states(mk, pt, cache), {}
    for t, s0 in base.items():
        b = mk.bars[pt.tf][t]
        s = cd_state(b, np.asarray(s0) > 0, pt.cd)[0] if pt.cd else np.asarray(s0, float)
        ch = donchian_on(mk, pt, t, b).astype(float) if pt.dn else None
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s = S11.mf_apply(s, fl, "e")
            ch = None if ch is None else S11.mf_apply(ch, fl, "e")
        s = s if ch is None else np.maximum(s, ch)
        m = S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s))
        out[t] = (s > 0, m)
    return out


# ───────────── позиции ─────────────
def positions14(mk, pt, cache=None):
    """Позиции бумаг точки P14: n мест по рангу `pt.rw` без замещения, вес места 1/n (или ∝ 1/σ при `wiv`) × множитель, на общей сетке баров; сумма весов ≤ 1 проверяется."""
    n, bs = pt.o("top"), bar_states14(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, w = month_ranks14(mk, pt, grid)
    held = S12._alloc(sig & ok[mi], mi, order, n, n, False)
    p = (M.NT * w[mi] if pt.iv else S12.hold_weight(held.sum(axis=1), "Nu", n)[:, None]) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def scale_of(pt):
    return S12.scale_of(pt)
