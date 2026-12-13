"""Т-009, Л48: правила круга 19 (CEL_KARTOCHKA.md, «Круг 19 — сетка разработки», объявлена 08.12.2026 до счёта) — устойчивость отбора `p2`, `pq5` (Г30), ранг по остаточному моментуму `rbW` (Г31), выход на первом
баре следующей сессии `xo` (Г32); малые правки S3x (`nt`, `be` под `xd`, Г33) — прежние правила `cel_sel11`, `cel_sel13`, `cel_sel15`, их подключает `cel_sel18.s3_states`. Остальное — прежнее: полоса B4x с
фильтром `mf100e50`, канал Дончиана H1, `xd`, три места по рангу `dm63a63`. Только прошлое: ранг, бета и условие абсолютного моментума — по данным ДО первой сессии периода (`cel_sel4.before`), индекс — его
закрытие на дату сессии бумаги по прошлую сессию; состояние s[t] — позиция после закрытия бара t. Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение в счёте позиций.

p2 / pq5. Тройка по рангу — первые три бумаги ранга на пересмотре (до условия абсолютного моментума; ранг — по доходности за 63 сессии среди бумаг с историей). `p2`: в отбор попадает бумага, бывшая в тройке по рангу
  на этом и на прошлом пересмотре; `pq5`: бумага тройки на этом пересмотре, бывшая на прошлом пересмотре в первой пятёрке ранга. Условие абсолютного моментума действует сейчас, как у основы; на первом пересмотре
  (прошлого нет) отбора нет; свободные места — в деньгах, пустое место не занимает следующая по рангу.
rbW. Ранг — log C[i]/C[i−W] бумаги минус бета × log J[i]/J[i−W] индекса IMOEX (J — закрытие индекса на дату сессии бумаги, последнее не позже даты), i — последняя сессия строго раньше пересмотра; бета — отношение
  ковариации к дисперсии дневных log-доходностей бумаги и индекса за 126 сессий до i включительно (127 закрытий); i < 126 — бумага в ранг не входит. Условие абсолютного моментума — `dm63a63`.
xo. Выход при длинном состоянии, ставшем не длинным на баре t, исполняется на первом баре следующей сессии (бары между — позиция держится); если на том баре состояние снова длинное — выход отменён.
  Вход — как раньше. Порядок правил состояния: объединение сигналов под фильтром → `xd` | `xo` → множитель неполного входа."""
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
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_strat as S  # noqa: E402

njit = S.njit
BETA_WIN = 126                                                     # окно беты (сессий)
SP_PREV = {"p2": 3, "q5": 5}                                       # сколько первых по рангу на ПРОШЛОМ пересмотре дают право на отбор


# ───────────── xo ─────────────
@njit(cache=True)
def _xo_loop(s, first):
    f, pend = 0.0, False
    out = np.zeros(len(s))
    for t in range(len(s)):
        if f > 0.0:
            if pend and first[t]:
                pend = False
                if s[t] <= 0.0:
                    f = 0.0
            if f > 0.0 and s[t] <= 0.0:
                pend = True
        elif s[t] > 0.0:
            f = 1.0
        out[t] = f
    return out


def xo_state(b, s):
    """Состояние под `xo`: выход по сигналу s исполняется на первом баре следующей сессии, если там сигнал не длинный (иначе отменён); вход — как у s."""
    return _xo_loop(np.asarray(s, float), S16.first_bar_mask(b))


# ───────────── остаточный моментум ─────────────
def beta_of(c, ic, i, bw=BETA_WIN):
    """Бета бумаги к индексу по дневным log-доходностям за bw сессий до i включительно (c — закрытия бумаги по сессиям, ic — закрытия индекса на те же даты); нет bw+1 закрытий или дисперсия индекса нулевая — NaN."""
    if i < bw:
        return np.nan
    rs, ri = np.diff(np.log(c[i - bw:i + 1])), np.diff(np.log(ic[i - bw:i + 1]))
    var = float(np.var(ri, ddof=1))
    return float(np.cov(rs, ri, ddof=1)[0, 1]) / var if var > 1e-18 else np.nan


def resid_of(c, ic, i, w, bw=BETA_WIN):
    """Остаточный моментум: log c[i]/c[i−w] минус бета × log ic[i]/ic[i−w]; нет истории — −inf."""
    beta = beta_of(c, ic, i, bw)
    if i < max(w, bw) or not np.isfinite(beta):
        return -np.inf
    return float(np.log(c[i] / c[i - w]) - beta * np.log(ic[i] / ic[i - w]))


def index_on(mk, days):
    """Закрытие IMOEX на даты days (последнее не позже даты); нет индекса на дату — NaN."""
    dates, close = mk.ref["idx"]
    ix = np.searchsorted(dates, days, side="right") - 1
    return np.where(ix >= 0, np.asarray(close, float)[np.maximum(ix, 0)], np.nan)


def resid_scores(mk, f, w):
    """Остаточный моментум за w сессий по 17 бумагам на пересмотре f (данные до последней сессии строго раньше f); нет истории — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = SEL4.before(b.days, f)
        if i >= max(w, BETA_WIN):
            ic = index_on(mk, b.days)
            if np.isfinite(ic[i - max(w, BETA_WIN):i + 1]).all():
                r[j] = resid_of(b.c, ic, i, w)
    return r


# ───────────── отбор: устойчивость, ранг ─────────────
def steady_pick(order, prev, n, k):
    """Места по рангу order (первые n — «тройка»): бумаги тройки, бывшие в первых k ранга прошлого пересмотра prev; нет прошлого — пусто."""
    if prev is None:
        return []
    old = set(prev[:k])
    return [j for j in order[:n] if j in old]


def review19(mk, pt):
    """Отбор по месяцам пересмотра: (ключи, первые сессии, места [месяцев × 17] (−1 — нет), ok [месяцев × 17]). Ранг — доходность за 63 сессии либо остаточный моментум `pt.rb`; при `p2` / `pq5` места — бумаги
    тройки, прошедшие проверку устойчивости; ok — условие абсолютного моментума на пересмотре."""
    n, flags = pt.o("top"), SEL4.abs_flags(mk, pt.la)
    keys, firsts, rows, oks, prev = [], [], [], [], None
    for key, f in S16.first_sessions16(mk.cal["D"], "M").items():
        sc = resid_scores(mk, f, pt.rb) if pt.rb else SEL4.mom_scores(mk, f, 63)
        o = S16.ranking(sc)
        place = steady_pick(o, prev, n, SP_PREV[pt.sp]) if pt.sp else o
        row = np.full(M.NT, -1, dtype=np.int64)
        row[:len(place)] = place
        keys.append(key), firsts.append(f), rows.append(row), oks.append(SEL4.abs_pass(mk, f, flags))
        prev = o
    shape = (len(keys), M.NT)
    return np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape)


def month_ranks19(mk, pt, grid):
    """(order [месяцев × 17], индекс месяца по ключам сетки, ok [месяцев × 17], веса — нули) для `cel_sel12._alloc`; точка без `sp` и `rb` — как `cel_sel16.month_ranks16`."""
    if not (pt.sp or pt.rb):
        return S16.month_ranks16(mk, pt, grid)
    keys, _, order, ok = review19(mk, pt)
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(S16.period_key16(days, "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool)
    for i, k in enumerate(mon):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(mon), M.NT))


def selection_runs19(mk, pt, start=D.EVAL_START):
    """Заходы бумаг в отбор за период оценки (как `cel_sel16.selection_runs`, но места — по правилам круга 19): {runs, ses, per}."""
    if not (pt.sp or pt.rb):
        return S16.selection_runs(mk, pt, start)
    keys, firsts, order, ok = review19(mk, pt)
    sel = S16.selection_matrix(order, ok, pt.o("top"))
    cal = mk.cal["D"]
    ends = np.r_[np.searchsorted(cal, firsts[1:], side="left"), len(cal)] if len(firsts) else np.array([], int)
    ses = ends - np.searchsorted(cal, firsts, side="left") if len(firsts) else np.array([], int)
    use = firsts >= np.datetime64(start.date()) if len(firsts) else np.array([], bool)
    runs = tot_ses = tot_per = 0
    for j in range(M.NT):
        on = sel[:, j] & use
        starts = on & ~np.r_[False, on[:-1]]
        runs += int(starts.sum())
        tot_ses += int(ses[on].sum())
        tot_per += int(on.sum())
    return {"runs": runs, "ses": tot_ses / runs if runs else 0.0, "per": tot_per / runs if runs else 0.0}


# ───────────── состояния ─────────────
def s4_states_xo(mk, pt, cache=None):
    """{бумага: (сигнал bool, множитель)} точки S4 с `xo`: как `cel_sel16.bar_states16` (полоса, фильтр `mf`, канал `dn`), затем `xo`, затем неполный вход `e5` по состоянию после `xo`."""
    out = {}
    for t, s0 in R4.states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s = np.asarray(s0, float)
        ch = S14.donchian_on(mk, pt, t, b).astype(float) if pt.dn else None
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s = S11.mf_apply(s, fl, "e")
            ch = None if ch is None else S11.mf_apply(ch, fl, "e")
        s = xo_state(b, s if ch is None else np.maximum(s, ch))
        out[t] = (s > 0, S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s)))
    return out


def states19(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель)} точки круга 19: с `xo` — S4 `s4_states_xo`, S3 — состояние канала (`cel_sel18.s3_states`) под `xo`; иначе — как круг 18."""
    if not pt.xo:
        return S18.states18(mk, pt, cache)
    if pt.strat == "S4":
        return s4_states_xo(mk, pt, cache)
    return {t: (xo_state(mk.bars[pt.tf][t], s) > 0, m) for t, (s, m) in S18.s3_states(mk, pt, cache).items()}


def held_grid19(mk, pt, cache=None):
    """(бумаги, ключи баров бумаг, общая сетка ключей, held [ключи × 17] — кто занимает места, множитель [ключи × 17]): три места по рангу `month_ranks19`."""
    n, bs = pt.o("top"), states19(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = month_ranks19(mk, pt, grid)
    return tk, keys, grid, S12._alloc(sig & ok[mi], mi, order, n, n, False), mul


def positions19(mk, pt, cache=None):
    """Позиции бумаг точки P19 на общей сетке баров: вес места `cel_sel18.place_weight` × место × множитель; сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul = held_grid19(mk, pt, cache)
    p = S18.place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held19(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid19(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


if __name__ == "__main__":
    b = type("B", (), {"day": np.repeat(np.arange(3), 4)})()
    assert list(xo_state(b, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])) == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert steady_pick([4, 2, 7, 1, 0], [7, 2, 5, 4, 9], 3, 3) == [2, 7] and steady_pick([4, 2, 7, 1, 0], [7, 2, 5, 4, 9], 3, 5) == [4, 2, 7] and steady_pick([4, 2, 7], None, 3, 3) == []
    print("OK")
