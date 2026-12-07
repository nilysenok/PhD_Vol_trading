"""Т-009, Л44: правила круга 16 (CEL_KARTOCHKA.md, «Круг 16 — сетка разработки», объявлена 07.12.2026 до счёта) — отбор с памятью `hyK`, пересмотр отбора раз в квартал `qr`, отбор среди ликвидных `lqM`, вход на
первом баре следующей сессии `eo`, запрет выхода первые H сессий `mhH`. Остальное — прежние правила (`cel_sel15`, `cel_sel14`, `cel_sel13`): полоса B4x с фильтром рынка, канал Дончиана H1, `xd`, три места по рангу
`dm63a63`, S3f. Только прошлое: ранг, условие абсолютного моментума, оборот — по данным ДО первой сессии периода (`cel_sel4.before`); индекс — прошлая сессия; состояние s[t] — позиция после закрытия бара t.
Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение в самом счёте позиций.

hyK. В день пересмотра бумага ПРОШЛОГО отбора (занимавшая место и прошедшая условие абсолютного моментума) остаётся, если её ранг (по доходности за 63 сессии среди бумаг с историей) не хуже K и условие абсолютного
  моментума выполнено сейчас; свободные места (3 − оставшиеся) занимают лучшие по рангу из остальных; прошедшая место бумага без условия — место в деньгах (как у основы). K = 3 — основа побитно.
qr. Отбор пересматривается в первую сессию календарного квартала (январь, апрель, июль, октябрь) вместо месяца.
lqM. Кандидаты ранга — только M бумаг с наибольшей медианой дневного оборота в рублях (объём × закрытие дневных баров) за последние 252 сессии по прошлую сессию (история короче окна — окно усекается до имеющейся,
  как в `cel_sel4` для O; бумага без сессии не участвует); у остальных бумаг ранга нет; пересчёт в день пересмотра. Нет объёма в барах — ошибка (оборот не подменяется). У VTBR цены ряда приведены к
  единицам после обратного сплита 5000:1 (15.07.2024), объём — нет: до этой даты объём делится на 5000 (`unit_div`, тот же коэффициент, что у дивиденда, `cel_div.UNIT_FIX`).
eo. Вход (первое длинное состояние после нуля) исполняется на первом баре сессии, СЛЕДУЮЩЕЙ за сессией бара сигнала, если на этом баре состояние ещё длинное; иначе вход отменён. Выход — как раньше.
mhH. Сессия бара входа — первая из H: выход не исполняется на барах сессий входа … входа + H − 1; с первого бара сессии входа + H позиция закрывается на первом баре, где состояние не длинное.
Порядок правил состояния: объединение полосы и канала под фильтром рынка → `xd` → `eo` | `mhH` → множитель неполного входа."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel17 as S17  # noqa: E402
import cel_strat as S  # noqa: E402

njit = S.njit
LQ_WIN = 252                                                      # окно медианы оборота (сессий)


# ───────────── периоды, ликвидность ─────────────
def period_key16(days, per):
    """Ключ периода по дням: `M` — календарный месяц (как `cel_sel4.period_key`); `Q` — календарный квартал (месяц от 1970 // 3)."""
    d = np.asarray(days).astype("datetime64[D]")
    return d.astype("datetime64[M]").astype(np.int64) // 3 if per == "Q" else SEL4.period_key(d, "M")


def first_sessions16(cal, per):
    """{ключ периода: первая сессия периода} по календарю дней."""
    k = period_key16(cal, per)
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], cal[first]))


def bar_mask16(b, sel, j, per):
    """Булева маска баров бумаги j: бумага отобрана в периоде бара (период без отбора — не отобрана)."""
    u, inv = np.unique(period_key16(b.day, per), return_inverse=True)
    return np.array([bool(sel[x][j]) if x in sel else False for x in u])[inv]


def unit_div(t, days):
    """Делитель единиц объёма по дням: у бумаги с обратным сплитом (`cel_div.UNIT_FIX`, VTBR 5000:1 с 15.07.2024) цены ряда приведены к единицам после сплита, объём — нет: до даты события объём делится на коэффициент
    (так же, как дивиденд умножается на него), иначе оборот в рублях завышен в 5000 раз."""
    fix = DIV.UNIT_FIX.get(t)
    return np.ones(len(days)) if fix is None else np.where(np.asarray(days, "datetime64[D]") < fix[0], fix[1], 1.0)


def turnover_median(mk, f, win=LQ_WIN):
    """Медиана дневного оборота в рублях (объём × закрытие дневных баров, объём в единицах цены — `unit_div`) за последние win сессий по прошлую сессию (строго раньше f) по 17 бумагам; нет сессии — −inf;
    нет объёма — ошибка."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        if b.v is None:
            raise ValueError(f"{t}: в дневных барах нет объёма — оборот в рублях не определён")
        i = SEL4.before(b.days, f)
        if i >= 0:
            lo = max(0, i - win + 1)
            r[j] = float(np.median(b.v[lo:i + 1] / unit_div(t, b.days[lo:i + 1]) * b.c[lo:i + 1]))
    return r


def liquid_mask(mk, f, m):
    """M бумаг с наибольшей медианой оборота (равенство — по порядку списка бумаг); без истории не отбираются."""
    return SEL4.top_mask(turnover_median(mk, f), m)


# ───────────── отбор: ранг, память, ликвидность ─────────────
def ranking(score):
    """Номера бумаг по убыванию счёта (равенство — по порядку списка); −inf (нет истории) не входит."""
    return [int(j) for j in np.argsort(-score, kind="stable") if np.isfinite(score[j])]


def hy_pick(order, ok, prev, n, k):
    """(места, отобранные): места — бумаги прошлого отбора prev с рангом (позиция в order) меньше k и ok, затем лучшие по рангу из остальных до n мест; отобранные — места с ok (в рынке)."""
    rank = {j: r for r, j in enumerate(order)}
    kept = [j for j in sorted(prev, key=lambda x: rank.get(x, len(order))) if j in rank and rank[j] < k and ok[j]][:n]
    places = kept + [j for j in order if j not in kept][:n - len(kept)]
    return places, [j for j in places if ok[j]]


def opt(pt, key, default=0):
    """Правило круга 16 у точки (`hy`, `qr`, `lq`, `eo`, `mh`); у точки прежних кругов (основа) — по умолчанию (правило выключено)."""
    return getattr(pt, key, default)


def scores16(mk, pt, f):
    """Счёт ранга в день f: доходность за `pt.rw` сессий (63); при `lqM` — только у M самых ликвидных (у остальных −inf)."""
    sc = SEL4.mom_scores(mk, f, opt(pt, "rw", 63))
    return np.where(liquid_mask(mk, f, opt(pt, "lq")), sc, -np.inf) if opt(pt, "lq") else sc


def review16(mk, pt):
    """Отбор по периодам пересмотра (месяц; квартал при `pt.qr`): (ключи, первые сессии, места [периодов × 17] (−1 — нет), ok [периодов × 17]). Места — первые n по рангу либо при `hyK` — с памятью."""
    per, n, flags = "Q" if opt(pt, "qr") else "M", pt.o("top"), SEL4.abs_flags(mk, pt.la)
    keys, firsts, rows, oks, prev = [], [], [], [], []
    for key, f in first_sessions16(mk.cal["D"], per).items():
        o, ok = ranking(scores16(mk, pt, f)), SEL4.abs_pass(mk, f, flags)
        if opt(pt, "hy"):
            o, prev = hy_pick(o, ok, prev, n, pt.hy)
        row = np.full(M.NT, -1, dtype=np.int64)
        row[:len(o)] = o
        keys.append(key), firsts.append(f), rows.append(row), oks.append(ok)
    shape = (len(keys), M.NT)
    return np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape)


def selection_matrix(order, ok, n):
    """Бумаги в рынке по периодам [периодов × 17]: первые n мест, прошедшие условие."""
    sel = np.zeros(order.shape, bool)
    for i, row in enumerate(order):
        r = row[:n]
        sel[i, r[r >= 0]] = True
    return sel & ok


def month_ranks16(mk, pt, grid):
    """(order [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17], веса — нули) для `cel_sel12._alloc`; периоды без первой сессии в календаре — order −1, ok истинно."""
    assert not (pt.pu or pt.pq), "P16: ранг по доле растущих дней не поддержан"
    keys, _, order, ok = review16(mk, pt)
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(period_key16(days, "Q" if pt.qr else "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool)
    for i, k in enumerate(mon):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(mon), M.NT))


def select_s3(mk, pt):
    """S3: {ключ периода: булев вектор 17} — бумаги в рынке по `review16`."""
    keys, _, order, ok = review16(mk, pt)
    sel = selection_matrix(order, ok, pt.o("top"))
    return {int(k): sel[i] for i, k in enumerate(keys)}


def selection_runs(mk, pt, start=D.EVAL_START):
    """Заходы бумаг в отбор за период оценки (с `start`): {runs: число заходов (серий подряд идущих периодов в рынке) по 17 бумагам, ses: средняя длина захода в сессиях, per: в периодах}; нет заходов — нули."""
    keys, firsts, order, ok = review16(mk, pt)
    sel = selection_matrix(order, ok, pt.o("top"))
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


# ───────────── состояния: eo, mh ─────────────
def first_bar_mask(b):
    """Первый бар сессии: предыдущий бар ряда принадлежит другому дню (первый бар ряда — тоже первый)."""
    return np.r_[True, b.day[1:] != b.day[:-1]]


@njit(cache=True)
def _eo_loop(s, first):
    out = np.zeros(len(s))
    f, pend = 0.0, False
    for t in range(len(s)):
        if f > 0.0:
            f = 1.0 if s[t] > 0.0 else 0.0
            pend = False
        else:
            if first[t]:
                if pend and s[t] > 0.0:
                    f = 1.0
                pend = False
            if f == 0.0 and s[t] > 0.0:
                pend = True
        out[t] = f
    return out


@njit(cache=True)
def _mh_loop(s, sess, h):
    out = np.zeros(len(s))
    f, es = 0.0, 0
    for t in range(len(s)):
        if f > 0.0:
            if s[t] <= 0.0 and sess[t] - es >= h:
                f = 0.0
        elif s[t] > 0.0:
            f, es = 1.0, sess[t]
        out[t] = f
    return out


def eo_state(b, s):
    """Состояние под `eo`: вход — на первом баре следующей сессии, если состояние s там длинное; выход — по s."""
    return _eo_loop(np.asarray(s, float), first_bar_mask(b))


def mh_state(b, s, h):
    """Состояние под `mhH`: выход по s не раньше сессии входа + h (сессии — номера дней бумаги `b.didx`)."""
    return _mh_loop(np.asarray(s, float), np.asarray(b.didx, np.int64), int(h))


def rule_state(b, s, pt):
    """Правило состояния точки P16 (`eo` | `mhH`) поверх сигнала s; прочие точки — без изменений."""
    if opt(pt, "tp", 0.0):                                                                                       # Л45: `tpG` круга 17 (`cel_sel17`)
        return S17.tp_state(b.c, s, pt.tp)
    if pt.eo:
        return eo_state(b, s)
    return mh_state(b, s, pt.mh) if pt.mh else np.asarray(s, float)


# ───────────── состояния и позиции ─────────────
def bar_states16(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель веса по барам)} точки S4: как `cel_sel15.bar_states15`, но после `xd` — правило `eo` | `mhH`, затем неполный вход `e5` (множитель по состоянию после правил)."""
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
            s = S15.xe_state(b, s, pt.xe)
        s = rule_state(b, s, pt)
        m = S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s))
        out[t] = (s > 0, m)
    return out


def positions_s4(mk, pt, cache=None):
    """Позиции бумаг точки S4 круга 16: три места по рангу (`month_ranks16`), вес места 1/3 × множитель, на общей сетке баров; сумма весов ≤ 1 проверяется."""
    n, bs = pt.o("top"), bar_states16(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = month_ranks16(mk, pt, grid)
    held = S12._alloc(sig & ok[mi], mi, order, n, n, False)
    p = S12.hold_weight(held.sum(axis=1), pt.wm, n)[:, None] * held * mul                                      # Л45: веса точки (`Nu` — прежние, `S50` — круг 17)
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def positions_s3(mk, pt, cache=None):
    """S3: состояние канала (`cel_sel13`) под `xd` и `eo` | `mhH`, множитель, маска отбора `select_s3`, вес 17 / N; сумма весов ≤ 1 проверяется."""
    bs, sel, k = S13.bar_states13(mk, pt, cache), select_s3(mk, pt), R2.weight_k(pt.o("top"), pt.wts)
    per, pos = "Q" if pt.qr else "M", {}
    for t, (s, m) in bs.items():
        b = mk.bars[pt.tf][t]
        s = S15.xe_state(b, s, pt.xe) > 0 if pt.xe else s
        s = rule_state(b, s, pt) > 0
        pos[t] = s * m * bar_mask16(b, sel, D.TICKERS.index(t), per) * k
    S13.grid_leverage(mk, pt, pos)
    return pos


def positions16(mk, pt, cache=None):
    """Позиции бумаг точки P16 (S3 — `positions_s3`, S4 — `positions_s4`)."""
    return (positions_s3 if pt.strat == "S3" else positions_s4)(mk, pt, cache)


def scale_of(pt):
    return S12.scale_of(pt)
