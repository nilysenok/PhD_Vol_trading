"""Т-009, Л54: правила круга 23 (CEL_KARTOCHKA.md, «Круг 23 — сетка разработки», объявлена 08.12.2026 до счёта) — допуск по прибыльности сигнала основы на бумаге `spW` и `spWd` (Г42), частота пересмотра отбора
`w1`, `w2` (Г43), два разнородных сигнала `aDN`, `aST` (Г44). Остальное — прежнее: состояния S4u / S3x (`cel_sel19.states19`), три места по рангу `dm63`, условие `a63` (`cel_sel16.review16`, `cel_sel4`).
Только прошлое: допуск, ранг и условие абсолютного моментума — по данным ДО первой сессии периода пересмотра (`cel_sel4.before`); состояние s[t] — позиция после закрытия бара t; Supertrend H4 — по последнему
ЗАКРЫТОМУ четырёхчасовому бару (`cel_sel11.closed_index`). Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение `cel_sel12.check_leverage`.

spW. Сигнал основы на бумаге — состояние `cel_sel19.states19` основы без отбора, без неполного входа `mf100e50` и без фильтра рынка, вес 1 (S4u — объединение полосы и канала, S3x — канал с `xd`). Дневная доходность
  сигнала — `cel_metr.bar_series` (состояние × доходность бумаги, исполнение по закрытию, дивиденды как у точки, комиссия 0,05 % на сменах состояния) минус комиссия. Допуск на сессии k: сумма за W сессий бумаги
  по k включительно больше нуля, история короче W сессий — нет. На пересмотре (первая сессия периода f) допуск — по последней сессии строго раньше f; недопущенная бумага в ранг не входит (место получает следующая по
  рангу допущенная), условие `a63` — как у основы (прошедшая ранг, но не `a63` место держит в деньгах).
spWd (второе прочтение). Отбор как у spW; сверх того позиция бумаги закрыта на всех барах сессии d, если допуск по последней сессии строго раньше d не выполнен; место при этом не отдаётся.
w1, w2. Пересмотр отбора (ранг, `a63`) — в первую сессию календарной недели (ISO, понедельник) либо двухнедельного периода; недели считаются от недели первой сессии календаря рынка (нулевая), период
  двух недель — (номер недели − нулевая) // 2.
aDN. S4: состояние = min(полоса Supertrend, канал Дончиана H1 N) (вместо max у основы); затем `xd`, правила состояния и неполный вход `mf100e50` по состоянию после пересечения.
aST. S3: состояние канала после `xd` И состояние полосы Supertrend H4 p40 m3 по последнему закрытому четырёхчасовому бару на каждом часовом баре (закрытие H4-бара — на его последнем часовом баре)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid22 as G22  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel22 as S22  # noqa: E402


# ───────────── периоды пересмотра ─────────────
def period_key23(days, wk, wk0):
    """Ключ периода пересмотра: 0 — календарный месяц; 1 — календарная неделя (ISO); 2 — двухнедельный период ((неделя − wk0) // 2, wk0 — неделя первой сессии календаря)."""
    if wk == 0:
        return SEL4.period_key(days, "M")
    k = SEL4.period_key(days, "W")
    return k if wk == 1 else (k - wk0) // 2


def week0(cal):
    """Номер недели первой сессии календаря рынка (нулевая неделя счёта)."""
    return int(SEL4.period_key(np.asarray(cal)[:1], "W")[0])


def first_sessions23(cal, wk):
    """{ключ периода: первая сессия периода} по календарю дней."""
    k = period_key23(cal, wk, week0(cal))
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], cal[first]))


# ───────────── допуск по сигналу ─────────────
def window_flags(net, w):
    """adm[i]: сумма дневных доходностей net за w сессий по i включительно больше нуля; i < w − 1 (истории короче w) — нет."""
    out = np.zeros(len(net), bool)
    if len(net) >= w:
        out[w - 1:] = sliding_window_view(np.asarray(net, float), w).sum(axis=1) > 0
    return out


def signal_net(mk, pt, t, sig):
    """Дневная доходность сигнала sig (bool по барам) на бумаге t после комиссии: `cel_metr.bar_series` (исполнение по закрытию, дивиденды рынка mk)."""
    sr = M.bar_series(mk.bars[pt.tf][t], np.asarray(sig, float))
    return sr["g_close"] - sr["cost"]


def admission(mk, pt, cache=None):
    """{бумага: (дни бумаги, adm по дням)}: допуск по сумме за pt.spw сессий сигнала основы (состояния основы без отбора и без `e5`)."""
    return {t: (mk.bars[pt.tf][t].days, window_flags(signal_net(mk, pt, t, s), pt.spw)) for t, (s, _) in S19.states19(mk, replace(pt, e5=(), spw=0, spd=0), cache).items()}


def admitted_at(days, adm, f):
    """Допуск на дату f: флаг последней сессии строго раньше f (нет такой — не допущена)."""
    i = SEL4.before(days, f)
    return i >= 0 and bool(adm[i])


def admitted_vector(adm, f):
    """bool [17]: бумаги, допущенные на дату f."""
    return np.array([t in adm and admitted_at(*adm[t], f) for t in D.TICKERS], bool)


def daily_gate(mk, pt, tk, keys, grid, adm):
    """bool [ключи сетки × 17]: допуск по последней сессии строго раньше дня бара (проверка ежедневно, `spWd`)."""
    g = np.zeros((len(grid), M.NT), bool)
    for t in tk:
        days, a = adm[t]
        i = np.searchsorted(days, mk.bars[pt.tf][t].day, side="left") - 1
        g[:, D.TICKERS.index(t)] = S12.on_grid(grid, keys[t], (i >= 0) & a[np.maximum(i, 0)], False)
    return g


# ───────────── отбор ─────────────
def review23(mk, pt, adm=None):
    """Отбор по периодам пересмотра (месяц; неделя `w1`; две недели `w2`): (ключи, первые сессии, места [периодов × 17] (−1 — нет), ok — условие `a63`, допущено бумаг [периодов] (spW; иначе пусто)).
    При `spW` бумага без допуска на дату пересмотра в ранг не входит."""
    flags, keys, firsts, rows, oks, nadm = SEL4.abs_flags(mk, pt.la), [], [], [], [], []
    for key, f in first_sessions23(mk.cal["D"], pt.wk).items():
        sc = S16.scores16(mk, pt, f)
        if pt.spw:
            av = admitted_vector(adm, f)
            sc = np.where(av, sc, -np.inf)
            nadm.append(int(av.sum()))
        row, o = np.full(M.NT, -1, dtype=np.int64), S16.ranking(sc)
        row[:len(o)] = o
        keys.append(key), firsts.append(f), rows.append(row), oks.append(SEL4.abs_pass(mk, f, flags))
    shape = (len(keys), M.NT)
    return (np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape), np.array(nadm, dtype=np.int64))


def ranks23(mk, pt, grid, adm=None):
    """(порядок [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17], веса — нули) для `cel_sel12._alloc`; период без первой сессии в календаре — order −1, ok истинно."""
    keys, _, order, ok, _ = review23(mk, pt, adm)
    days = (grid // 64).astype("datetime64[D]")
    per, inv = np.unique(period_key23(days, pt.wk, week0(mk.cal["D"])), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(per), M.NT), -1, dtype=np.int64), np.ones((len(per), M.NT), bool)
    for i, k in enumerate(per):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(per), M.NT))


# ───────────── состояния ─────────────
def combine_and(band, chan):
    """Полоса И канал одновременно (у основы S4u — объединение: максимум)."""
    return np.minimum(band, chan)


def and_states(mk, pt, cache=None):
    """{бумага: (сигнал bool, множитель)} точки S4 `aDN`: как `cel_sel16.bar_states16`, но полоса и канал (H1, N = pt.dn) — пересечением; затем `xd`, правило состояния, неполный вход по состоянию после пересечения."""
    assert not pt.mf and pt.dn, "aDN: фильтр mf и канал dn"
    out = {}
    for t, s0 in R4.states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s = combine_and(np.asarray(s0, float), S14.donchian_on(mk, pt, t, b).astype(float))
        s = S16.rule_state(b, S15.xe_state(b, s, pt.xe) if pt.xe else s, pt)
        out[t] = (s > 0, S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s)))
    return out


def closed_up(s_hi, last_lo, n):
    """Состояние старшего таймфрейма на n младших барах по последнему ЗАКРЫТОМУ старшему бару (закрывшемуся не позже закрытия младшего бара; ещё нет — не длинное); last_lo — последний младший бар каждого старшего."""
    ci = S11.closed_index(last_lo, n)
    return (ci >= 0) & (np.asarray(s_hi, float)[np.maximum(ci, 0)] > 0)


def st_states(mk, pt, cache=None):
    """{бумага: (сигнал bool, множитель)} точки S3 `aST`: канал после `xd` (`cel_sel18.s3_states`) И полоса Supertrend H4 p40 m3 по последнему закрытому четырёхчасовому бару."""
    assert pt.tf == "H1", "aST: часовые бары"
    h4 = R4.states(mk, G16.base_point(G22.S4U), cache)
    out = {}
    for t, (s, m) in S18.s3_states(mk, pt, cache).items():
        h1 = mk.bars["H1"][t]
        out[t] = (np.asarray(s, bool) & closed_up(h4[t], S11.last_lo_of_hi(h1, mk.bars["H4"][t], "H4"), len(h1.c)), m)
    return out


def states23(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точки P23: `aDN` — `and_states`, `aST` — `st_states`, прочие — как точка круга 22 (основа)."""
    return and_states(mk, pt, cache) if pt.ag == "dn" else st_states(mk, pt, cache) if pt.ag == "st" else S22.states22(mk, pt, cache)


# ───────────── места и позиции ─────────────
def held_grid23(mk, pt, cache=None):
    """(бумаги, ключи баров, общая сетка, held [ключи × 17] — кто занимает места (при `spWd` — с ежедневным допуском), множитель [ключи × 17], допуск {бумага: (дни, adm)} или None)."""
    n, bs = pt.o("top"), states23(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    adm = admission(mk, pt, cache) if pt.spw else None
    order, mi, ok, _ = ranks23(mk, pt, grid, adm)
    held = S12._alloc(sig & ok[mi], mi, order, n, n, False)
    if pt.spd:
        held = held & daily_gate(mk, pt, tk, keys, grid, adm)
    return tk, keys, grid, held, mul, adm


def positions23(mk, pt, cache=None):
    """Позиции бумаг точки P23 на общей сетке баров: вес места `cel_sel18.place_weight` × место × множитель; сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul, _ = held_grid23(mk, pt, cache)
    p = S18.place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held23(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid23(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


def selection_stats23(mk, pt, cache=None, start=D.EVAL_START):
    """Статистика отбора за период оценки (с start): runs, ses, per — заходы бумаг в отбор (как `cel_sel19.selection_runs19`); turn — оборот отбора: средняя доля мест, сменивших бумагу за пересмотр
    (места — первые n по рангу, сравнение с прошлым пересмотром); adm — для spW среднее число допущенных бумаг на дату пересмотра (иначе ключа нет)."""
    n = pt.o("top")
    keys, firsts, order, ok, nadm = review23(mk, pt, admission(mk, pt, cache) if pt.spw else None)
    sel, cal = S16.selection_matrix(order, ok, n), mk.cal["D"]
    ends = np.r_[np.searchsorted(cal, firsts[1:], side="left"), len(cal)]
    ses = ends - np.searchsorted(cal, firsts, side="left")
    use = firsts >= np.datetime64(start.date())
    runs = tot_ses = tot_per = 0
    for j in range(M.NT):
        on = sel[:, j] & use
        runs, tot_ses, tot_per = runs + int((on & ~np.r_[False, on[:-1]]).sum()), tot_ses + int(ses[on].sum()), tot_per + int(on.sum())
    top = [set(r[:n][r[:n] >= 0]) for r in order]
    ch = [len(top[i] - top[i - 1]) / n for i in range(1, len(top)) if use[i]]
    out = {"runs": runs, "ses": tot_ses / runs if runs else 0.0, "per": tot_per / runs if runs else 0.0, "turn": float(np.mean(ch)) if ch else 0.0}
    return {**out, "adm": float(nadm[use].mean())} if pt.spw and use.any() else out


if __name__ == "__main__":
    assert list(window_flags([1.0, -2, 1, 1, 0.5], 2)) == [False, False, False, True, True] and not window_flags([1.0], 2).any()
    assert list(combine_and(np.array([1.0, 1, 0, 0]), np.array([1.0, 0, 1, 0]))) == [1, 0, 0, 0]
    assert list(closed_up([1, 0, 1], np.array([3, 7, 8]), 9)) == [0, 0, 0, 1, 1, 1, 1, 0, 1]
    print("OK")
