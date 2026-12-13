"""Т-009, Л43: правила круга 15 (CEL_KARTOCHKA.md, «Круг 15 — сетка разработки», объявлена 07.12.2026 до счёта) — решение о выходе и входе раз в день (`xd`, `ed`), доля растущих дней (`puW`, `pQ`).
Остальное — прежние правила: полоса B4x с фильтром рынка `mfLe` / `mfLeF`, канал Дончиана H1 как второй сигнал `uDN` (`cel_sel14`), три места по рангу, S3f (`cel_sel13`). Только прошлое: ранг, условие
абсолютного моментума и доля растущих дней — по данным ДО первой сессии периода (`cel_sel4.before`), индекс — прошлая сессия; состояние s[t] — позиция после закрытия бара t. Плеча нет: сумма весов
(позиции / 17) на любом баре не больше 1 — проверка-утверждение в самом счёте позиций.

xd / ed. Последний бар сессии — бар, за которым в ряду бумаги идёт бар другого дня (расписание, не данные следующей сессии: на нём решение принимается по состоянию ЭТОГО бара). `xd`: позиция, открытая
  по сигналу (полоса ЛИБО канал, под фильтром рынка), закрывается только на последнем баре сессии, если на нём сигнал не длинный; вход — на любом баре (как раньше). `ed`: и вход, и выход — только на
  последнем баре сессии (внутри дня позиция не меняется). Для H4 последний бар сессии — последний блок H4 дня (один час 18:00), для канала H1 — состояние на последнем часовом баре сессии (то же значение).
  Прочтение карточки: решение принимается по объединённому сигналу после фильтров рынка; множитель неполного входа `e5` считается по уже «дневному» состоянию.
puW. Доля растущих дней бумаги — доля сессий из последних W (дневное закрытие выше закрытия предыдущей сессии) по прошлую сессию включительно; нет W + 1 закрытий — бумага не участвует. Ранг `puW` —
  по этой доле (равенство — по порядку списка бумаг, как у прежних рангов), условие абсолютного моментума — `dm63a63` (проходит, только если доходность за 63 сессии выше накопленной ставки).
pQ. К условию `dm63a63` добавлено: доля растущих дней за 63 сессии не ниже Q % (целочисленное сравнение число × 100 ≥ Q × 63); непрошедшая бумага НЕ заменяется, место — в деньгах."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_strat as S  # noqa: E402

njit = S.njit


# ───────────── последний бар сессии, решение раз в день ─────────────
def last_bar_mask(b):
    """Последний бар сессии: следующий бар ряда принадлежит другому дню (последний бар ряда — тоже последний)."""
    return np.r_[b.day[1:] != b.day[:-1], True]


@njit(cache=True)
def _xe_loop(s, last, any_entry):
    out = np.zeros(len(s))
    f = 0.0
    for t in range(len(s)):
        if last[t]:
            f = 1.0 if s[t] > 0.0 else 0.0
        elif f > 0.0 or (any_entry and s[t] > 0.0):
            f = 1.0
        out[t] = f
    return out


def xe_state(b, s, mode):
    """Состояние под правилом `xd` (выход только на последнем баре сессии) или `ed` (вход и выход только на нём) по сигналу s баров b."""
    return _xe_loop(np.asarray(s, float), last_bar_mask(b), mode == "xd")


# ───────────── доля растущих дней ─────────────
def up_count(mk, f, w):
    """Число растущих дней (закрытие выше предыдущего) за последние w сессий по прошлую сессию (последняя сессия строго раньше f) по 17 бумагам; нет w + 1 закрытий — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = SEL4.before(b.days, f)
        if i >= w:
            r[j] = float(np.sum(b.c[i - w + 1:i + 1] > b.c[i - w:i]))
    return r


def share_pass(cnt, w, q):
    """Доля растущих дней (число cnt за w сессий) не ниже q %: целочисленное сравнение cnt × 100 ≥ q × w; бумага без истории не проходит."""
    return np.isfinite(cnt) & (np.where(np.isfinite(cnt), cnt, 0.0) * 100 >= q * w)


def month_ranks15(mk, pt, grid):
    """(order, индекс периода, ok, веса) как `cel_sel14.month_ranks14`; при `pt.pu` ранг — по доле растущих дней за pu сессий, при `pt.pq` к условию ok добавлена доля за 63 сессии не ниже pq %."""
    order, inv, ok, w = S14.month_ranks14(mk, pt, grid)
    if not (pt.pu or pt.pq):
        return order, inv, ok, w
    days = (grid // 64).astype("datetime64[D]")
    mon = np.unique(S14.period_key14(days, pt.per))
    first = S14.first_sessions14(mk.cal["D"], pt.per)
    for i, key in enumerate(mon):
        if key not in first:
            continue
        if pt.pu:
            sc = up_count(mk, first[key], pt.pu)
            o = np.argsort(-sc, kind="stable")
            o = o[np.isfinite(sc[o])]
            order[i], order[i, :len(o)] = -1, o
        if pt.pq:
            ok[i] &= share_pass(up_count(mk, first[key], G15.PQ_WIN), G15.PQ_WIN, pt.pq)
    return order, inv, ok, w


def select_s3(mk, pt):
    """S3: {месяц: булев вектор 17} — N сильнейших (по доходности за 63 сессии либо по доле растущих дней `pu`), прошедшие `dm63a63` и при `pq` долю растущих дней; непрошедшая не заменяется."""
    flags, out = SEL4.abs_flags(mk, pt.la), {}
    for key, f in SEL4.first_sessions(mk.cal["D"], "M").items():
        sc = up_count(mk, f, pt.pu) if pt.pu else SEL4.mom_scores(mk, f, 63)
        ok = SEL4.abs_pass(mk, f, flags)
        if pt.pq:
            ok = ok & share_pass(up_count(mk, f, G15.PQ_WIN), G15.PQ_WIN, pt.pq)
        out[key] = SEL4.combine_abs(sc, ok, pt.o("top"))
    return out


# ───────────── состояния и позиции ─────────────
def bar_states15(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель веса по барам)} точки S4: полоса (`cel_run4.states`), фильтр рынка `mf` (режим `e`), канал `dn` под тем же фильтром, объединение, правило `xe`
    (раз в день), затем неполный вход `e5` (множитель по состоянию после `xe`)."""
    base, out = R4.states(mk, pt, cache), {}
    for t, s0 in base.items():
        b = mk.bars[pt.tf][t]
        s = np.asarray(s0, float)
        ch = S14.donchian_on(mk, pt, t, b).astype(float) if pt.dn else None
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s = S11.mf_apply(s, fl, "e")
            ch = None if ch is None else S11.mf_apply(ch, fl, "e")
        s = s if ch is None else np.maximum(s, ch)
        if pt.xe:
            s = xe_state(b, s, pt.xe)
        m = S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s))
        out[t] = (s > 0, m)
    return out


def positions_s4(mk, pt, cache=None):
    """Позиции бумаг точки S4 круга 15: три места по рангу, вес места 1/3 × множитель, на общей сетке баров; сумма весов ≤ 1 проверяется."""
    n, bs = pt.o("top"), bar_states15(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = month_ranks15(mk, pt, grid)
    held = S12._alloc(sig & ok[mi], mi, order, n, n, False)
    p = S12.hold_weight(held.sum(axis=1), "Nu", n)[:, None] * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def positions_s3(mk, pt, cache=None):
    """S3: состояние канала (`cel_sel13`) под `xd`, множитель, маска отбора `select_s3`, вес 17 / N; сумма весов ≤ 1 проверяется."""
    bs, sel, k = S13.bar_states13(mk, pt, cache), select_s3(mk, pt), R2.weight_k(pt.o("top"), pt.wts)
    pos = {}
    for t, (s, m) in bs.items():
        b = mk.bars[pt.tf][t]
        s = xe_state(b, s, pt.xe) > 0 if pt.xe else s
        pos[t] = s * m * SEL4.bar_mask(b, sel, D.TICKERS.index(t), "M") * k
    S13.grid_leverage(mk, pt, pos)
    return pos


def positions15(mk, pt, cache=None):
    """Позиции бумаг точки P15 (S3 — `positions_s3`, S4 — `positions_s4`)."""
    return (positions_s3 if pt.strat == "S3" else positions_s4)(mk, pt, cache)


def scale_of(pt):
    return S12.scale_of(pt)
