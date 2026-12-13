"""Т-009, Л41: правила круга 13 (CEL_KARTOCHKA.md, «Т-009 … круг 13», объявлен 07.12.2026 до счёта) — S3: канал выхода M, выход по времени `ntT_g`, фильтры на вход, подтверждение полосой B4x (x1, x2), защита
безубытка `beG`; S4: фильтр рынка по Supertrend индекса `mxSTp` и по ширине рынка `brQ`, другое ранжирование (`lm21`, `lm126`, `lm252s21`, `rm63`, `hi252`, `dm63a63`, `lm63` с недельным пересмотром),
доращивание `mfLe50u` и `pyG`. Только прошлое: индекс, ранги, доля бумаг и состояние — по данным ДО первой сессии периода / до сессии бара (последняя ЗАВЕРШЁННАЯ сессия строго раньше дня бара); состояние
s[t] — позиция после закрытия бара t (как в `cel_sel12`). Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение в самом счёте позиций.

mxSTp. Supertrend IMOEX (период p, множитель 3) по дневным high, low, close (`cel_dannye13`); флаг «вверх» — направление последней завершённой сессии строго раньше дня бара.
brQ. Число бумаг из 17, у которых направление собственной полосы B4x на закрытии сессии вверх, делённое на 17 (бумага без истории — не в длинном состоянии, знаменатель всегда 17); флаг — доля ≥ Q по
  последней завершённой сессии строго раньше дня бара. Режим `e` — флаг только на входе (`cel_sel11.mf_apply`); `e50` — вход при флаге «вниз» с весом × 0,5, без доращивания (`cel_sel12.entry_mult`).
mfLe50u. Вход при индексе ниже средней — вес × 0,5; на первом баре сессии, когда индекс по прошлую сессию выше средней и состояние длинное, вес доводится до полного (дальше до следующего входа не меняется).
pyG. Любой вход — вес × 0,5; вес доводится до полного на баре ПОСЛЕ закрытия, не ниже цены входа × (1 + G).
beG (S3). После того как закрытие хоть раз было не ниже цены входа × (1 + G), позиция закрывается на закрытии бара, где закрытие не выше цены входа; новый вход — только по новому пробою.
ntT_g (S3) — `cel_sel11.nt_state` на состоянии канала; подтверждение cfB4x — вход по пробою канала при направлении Supertrend H4 p40 m3 вверх (последний ЗАКРЫТЫЙ бар H4), выход x1 — по каналу, x2 — либо при повороте вниз.
Ранги (по данным до первой сессии периода): lm{w} — log(C[i]/C[i−w]); lm252s21 — log(C[i−21]/C[i−252]); rm63 — доходность за 63 сессии / std (ddof = 1) дневных log-доходностей тех же 63 сессий; hi252 — C[i] / максимум
закрытий за 252 сессии; dm63a63 — как у S3f (63 сессии, проходит, только если доходность за 63 сессии выше накопленной ставки; непрошедшая НЕ заменяется)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel5 as SEL5  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402

njit = S.njit
PART = 0.5


# ───────────── ранги ─────────────
def score_vector(mk, f, rk):
    """Счёт ранжирования rk по 17 бумагам по данным до первой сессии периода f; нет истории — −inf."""
    if rk in ("lm21", "lm63", "lm126", "dm63a63"):
        return SEL4.mom_scores(mk, f, 63 if rk == "dm63a63" else int(rk[2:]))
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i, c = SEL4.before(b.days, f), b.c
        if rk == "lm252s21" and i >= 252:
            r[j] = np.log(c[i - 21] / c[i - 252])
        elif rk == "rm63" and i >= 63:
            sd = float(np.std(np.diff(np.log(c[i - 63:i + 1])), ddof=1))
            r[j] = np.log(c[i] / c[i - 63]) / sd if sd > 1e-12 else -np.inf
        elif rk == "hi252" and i >= 251:
            r[j] = c[i] / float(np.max(c[i - 251:i + 1]))
    return r


def month_ranks13(mk, pt, grid):
    """(order [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17]): ранг по `pt.rk` в первую сессию периода `pt.per` по данным до неё; ok — абсолютный фильтр dm63a63 (непрошедшая не заменяется)."""
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(SEL4.period_key(days, pt.per), return_inverse=True)
    first = SEL4.first_sessions(mk.cal["D"], pt.per)
    order, ok = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool)
    flags = SEL4.abs_flags(mk, pt.la) if pt.rk == "dm63a63" else None
    for i, key in enumerate(mon):
        if key in first:
            sc = score_vector(mk, first[key], pt.rk)
            o = np.argsort(-sc, kind="stable")
            o = o[np.isfinite(sc[o])]
            order[i, :len(o)] = o
            if flags is not None:
                ok[i] = SEL4.abs_pass(mk, first[key], flags)
    return order, inv.astype(np.int64), ok


# ───────────── флаги рынка ─────────────
def idx_up_st(mk, p, b, cache=None):
    """Supertrend IMOEX (период p, множитель 3) направлен вверх на последней завершённой сессии строго раньше дня бара b."""
    key = ("st13", p)
    if cache is None or key not in cache:
        dates, h, l, c = mk.ref["idx_hl"]
        d = (dates, S.supertrend_dir(h, l, c, p, 3.0))
        if cache is not None:
            cache[key] = d
    else:
        d = cache[key]
    return D.asof_flag(d[0], d[1], b.day, True) > 0


def breadth_count(mk, tf, st):
    """Число бумаг с длинным состоянием на закрытии каждой сессии календаря `mk.cal[tf]` (последнее состояние не позже сессии; бумага без истории — не длинная)."""
    cal, k = mk.cal[tf], np.zeros(len(mk.cal[tf]), dtype=np.int64)
    for t, s in st.items():
        b = mk.bars[tf][t]
        last = np.r_[b.day[1:] != b.day[:-1], True]
        days, sl = b.day[last], np.asarray(s)[last] > 0
        ix = np.searchsorted(days, cal, side="right") - 1
        k += np.where(ix >= 0, sl[np.maximum(ix, 0)], False)
    return k


def br_up(k, cal, b, q):
    """Доля бумаг в длинном состоянии на последней завершённой сессии строго раньше дня бара не меньше q % (целочисленное сравнение k × 100 ≥ q × 17)."""
    i = np.searchsorted(cal, b.day, side="left") - 1
    return (i >= 0) & (k[np.maximum(i, 0)] * 100 >= q * M.NT)


def flag_up(mk, pt, spec, t, b, st, cache):
    """Булев флаг «рынок разрешает» по условию spec = ('st', p) | ('br', Q) на барах b бумаги t."""
    if spec[0] == "st":
        return idx_up_st(mk, spec[1], b, cache)
    key = ("br13", pt.tf, pt.a, pt.b)
    if cache is None or key not in cache:
        k = breadth_count(mk, pt.tf, st)
        if cache is not None:
            cache[key] = k
    else:
        k = cache[key]
    return br_up(k, mk.cal[pt.tf], b, spec[1])


# ───────────── множители веса ─────────────
@njit(cache=True)
def _topup(s, up, first, part):
    out = np.ones(len(s))
    cur, prev = 1.0, 0.0
    for t in range(len(s)):
        if s[t] > 0.0:
            if prev <= 0.0:
                cur = 1.0 if up[t] else part
            elif cur < 1.0 and first[t] and up[t]:
                cur = 1.0
            out[t] = cur
        prev = s[t]
    return out


def topup_mult(s, flag, day, part=PART):
    """mfLe50u: вход при индексе ниже средней — вес part; на первом баре сессии при индексе выше средней и длинном состоянии вес доводится до полного."""
    first = np.r_[True, np.asarray(day)[1:] != np.asarray(day)[:-1]]
    return _topup(np.asarray(s, float), np.asarray(flag) > 0, first, float(part))


@njit(cache=True)
def _py(s, c, g, part):
    out = np.ones(len(s))
    prev, ec, conf = 0.0, 0.0, False
    for t in range(len(s)):
        if s[t] > 0.0:
            if prev <= 0.0:
                ec, conf = c[t], False
            out[t] = 1.0 if conf else part
            if c[t] >= ec * (1.0 + g):
                conf = True
        prev = s[t]
    return out


def py_mult(s, c, g, part=PART):
    """pyG: вход — вес part; полный вес на баре после закрытия не ниже цены входа × (1 + g)."""
    return _py(np.asarray(s, float), np.asarray(c, float), float(g), float(part))


# ───────────── защита безубытка (S3) ─────────────
@njit(cache=True)
def _be(up, c, g):
    out = np.zeros(len(c))
    s, armed, arm, ec = 0.0, True, False, 0.0
    for t in range(len(c)):
        if s > 0.0:
            if not up[t]:
                s = 0.0
            elif arm and c[t] <= ec:
                s = 0.0
                armed = False
            elif c[t] >= ec * (1.0 + g):
                arm = True
        elif up[t] and armed:
            s, ec, arm = 1.0, c[t], False
        if s == 0.0 and not up[t]:
            armed = True
        out[t] = s
    return out


def be_state(b, up, g):
    """beG: состояние канала `up` с защитой безубытка (после достижения цены входа × (1 + g) — выход при закрытии не выше цены входа; новый вход — только по новому пробою)."""
    return _be(np.asarray(up, np.bool_), np.asarray(b.c, float), float(g))


# ───────────── состояния ─────────────
def hi_band_up(mk, lo, t, hi_tf, p, m):
    """Направление Supertrend старшего таймфрейма (p, m) на барах lo: последний старший бар, закрывшийся не позже закрытия бара."""
    hi = mk.bars[hi_tf][t]
    uh = S11.band_up(hi, p, m)
    ci = S11.closed_index(S11.last_lo_of_hi(lo, hi, hi_tf), len(lo.c))
    return np.where(ci >= 0, uh[np.maximum(ci, 0)], False)


def s3_channel(mk, pt, cache=None):
    """{бумага: состояние канала S3 (N = pt.a, M = pt.m_exit) с подтверждением полосой pt.cf = (ТФ, p, m) и выходом pt.xit (1 — по каналу, 2 — либо при повороте полосы вниз)}."""
    key = ("s13", pt.tf, pt.a, pt.m_exit, pt.cf, pt.xit)
    if cache is not None and key in cache:
        return cache[key]
    out = {}
    for t, b in mk.bars[pt.tf].items():
        with np.errstate(invalid="ignore"):
            ent, hold = S2.s3_arrays(b, pt.a, pt.m_exit)
        if pt.cf:
            up = hi_band_up(mk, b, t, *pt.cf)
            ent, hold = ent & up, (hold & up if pt.xit == 2 else hold)
        out[t] = S2.run_engine(ent, hold, b.c)
    if cache is not None:
        cache[key] = out
    return out


def base_states(mk, pt, cache=None):
    """{бумага: состояние до фильтров рынка и отбора}: S4 — полоса точки (`cel_run4.states`); S3 — канал с подтверждением, затем выход по времени `pt.nt` либо защита безубытка `pt.be`."""
    if pt.strat == "S4":
        return R4.states(mk, pt, cache)
    st = s3_channel(mk, pt, cache)
    if pt.nt:
        return {t: S11.nt_state(mk.bars[pt.tf][t], s > 0, *pt.nt) for t, s in st.items()}
    if pt.be:
        return {t: be_state(mk.bars[pt.tf][t], s > 0, pt.be) for t, s in st.items()}
    return st


def bar_states13(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель веса по барам)}: состояние точки, фильтр `mf` (режим `e`), дополнительные флаги `fl` (режим `fm`: `e` — на вход, `e50` — вход с весом × 0,5), неполный вход `e5`
    (`ge` = ('u',) — с доращиванием при возврате индекса), доращивание `py`."""
    base = base_states(mk, pt, cache)
    st = S11.mf_states(mk, pt, base) if pt.mf else base
    out = {}
    for t, s0 in st.items():
        b, s, m = mk.bars[pt.tf][t], np.asarray(s0, float), np.ones(len(s0))
        for spec in pt.fl:
            f = np.where(flag_up(mk, pt, spec, t, b, base, cache), 1, -1)
            if pt.fm == "e":
                s = S11.mf_apply(s, f, "e")
            else:
                m = m * S12.entry_mult(s, f, PART)
        if pt.e5:
            fl = S12.flag_of(mk, pt, pt.e5[0], t)
            m = m * (topup_mult(s, fl, b.day, pt.e5[1]) if pt.ge == ("u",) else S12.entry_mult(s, fl, pt.e5[1]))
        if pt.ge and pt.ge[0] == "py":
            m = m * py_mult(s, b.c, pt.ge[1])
        out[t] = (s > 0, m)
    return out


# ───────────── позиции ─────────────
def grid_leverage(mk, pt, pos):
    """Плеча нет: на общей сетке баров сумма |позиций| / 17 не больше 1 (позиции pos — {бумага: массив по барам})."""
    tk = [t for t in D.TICKERS if t in pos]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    p = np.zeros((len(grid), M.NT))
    for t in tk:
        p[:, D.TICKERS.index(t)] = S12.on_grid(grid, keys[t], pos[t], 0.0)
    S12.check_leverage(p)


def positions_s3(mk, pt, cache=None):
    """S3: состояние × множитель × маска отбора `dm63a63` (N сильнейших за 63 сессии, пересмотр в первую сессию месяца) × 17 / N; сумма весов ≤ 1 проверяется."""
    bs, sel, k = bar_states13(mk, pt, cache), SEL5.select_v(mk, pt, cache), R2.weight_k(pt.o("top"), pt.wts)
    pos = {t: s * m * SEL4.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), "M") * k for t, (s, m) in bs.items()}
    grid_leverage(mk, pt, pos)
    return pos


def positions13(mk, pt, cache=None):
    """Позиции бумаг точки P13: S3 — `positions_s3`; S4 — места по рангу `pt.rk` (три места, без замещения), вес места 1/3 × множитель, на общей сетке баров; сумма весов ≤ 1 проверяется."""
    if pt.strat == "S3":
        return positions_s3(mk, pt, cache)
    n, bs = pt.o("top"), bar_states13(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok = month_ranks13(mk, pt, grid)
    held = S12._alloc(sig & ok[mi], mi, order, n, n, False)
    p = S12.hold_weight(held.sum(axis=1), "Nu", n)[:, None] * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def scale_of(pt):
    return S12.scale_of(pt)
