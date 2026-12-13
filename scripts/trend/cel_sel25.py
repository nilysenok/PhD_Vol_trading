"""Т-009, Л57: правила круга 25 (CEL_KARTOCHKA.md, «Круг 25 — сетка разработки», объявлена 08.12.2026 до счёта) — только S4: ранг `hhW` (круг 24, `cel_sel24.hh_scores`) с `xd` и с весами `wS50` (Г48), составной ранг
`ch126` (Г49), окна `hh63`, `hh189` и точка без `mf100e50` (Г50). Остальное — прежнее: состояния S4u / S4ux (`cel_sel22.states22` → `cel_sel19.states19`: сигнал основы, `xd` — выход только на последнем баре
сессии, множитель `mf100e50` у точек, где он есть; у точки без него `e5 = ()` — множитель 1), условие `a63` (`cel_sel4`), пересмотр отбора в первую сессию месяца, три места.
Только прошлое: ранг и условие абсолютного моментума — по данным ДО первой сессии периода пересмотра (`cel_sel4.before`); состояние s[t] — позиция после закрытия бара t. Плеча нет: сумма весов (позиции / 17)
на любом баре не больше 1 — проверка-утверждение `cel_sel12.check_leverage` в счёте позиций.

ch126. Среднее двух перцентильных мест по бумагам, у которых есть ОБА значения (иначе бумага в ранг не входит): места `hh126` (`cel_sel24.hh_scores`) и доходности за 63 сессии (`cel_sel4.mom_scores`); место —
  как у составного ранга круга 20 (`cel_sel20.mean_places`): (число бумаг со строго меньшим значением + (число равных − 1) / 2) / (n − 1). Равные значения ранга — порядок списка бумаг.
wS50. Позиция бумаги при k занятых местах (место и длинный сигнал): 1/k капитала, не больше 50 % (`cel_sel12.hold_weight`): одна бумага — 50 %, две — по 50 %, три — по 1/3; сумма весов ≤ 1."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel27 as S27  # noqa: E402


def scores25(mk, pt, f):
    """Счёт ранга в день f: `chW` (среднее мест `hhW` и доходности за 63 сессии) при pt.ch, иначе `hhW` круга 24; точки круга 26 с `cm` / `cr` — `cel_sel26.scores26`."""
    if getattr(pt, "q46_kind", ""):
        import cel_sel46
        return cel_sel46.scores46(mk, pt, f)
    if getattr(pt, "q45_kind", ""):
        import cel_sel45
        return cel_sel45.scores45(mk, pt, f)
    if getattr(pt, "q44_kind", ""):
        import cel_sel44
        return cel_sel44.scores44(mk, pt, f)
    if getattr(pt, "sq", 0):
        import cel_sel36                                                                                      # Л69: точки круга 36 с `sq126` / `sr126` — ранг с показателем «доходность / разброс» (`cel_sel36.scores36`)
        return cel_sel36.scores36(mk, pt, f)
    if getattr(pt, "cq", 0):
        import cel_sel35                                                                                    # Л68: точки круга 35 с `cr126` — ранг по ряду отношения к индексу (`cel_sel35.scores35`)
        return cel_sel35.scores35(mk, pt, f)
    if getattr(pt, "xw", 0):
        import cel_sel32                                                                                     # Л64: точки круга 32 с `xwK` — ранг без бумаг с наименьшей собственной долей (`cel_sel32.scores32`)
        return cel_sel32.scores32(mk, pt, f)
    if getattr(pt, "ce", 0) or getattr(pt, "da", 0):
        import cel_sel29                                                                                      # Л61: точки круга 29 с `chE` / `da` — `cel_sel29.scores29` (отложенный импорт)
        return cel_sel29.scores29(mk, pt, f)
    if getattr(pt, "pw", 0):
        return S27.scores27(mk, pt, f)                                                                       # Л59: точки круга 27 с весом места `p67` / `p33`
    if getattr(pt, "cm", "") or getattr(pt, "cr", 0):
        import cel_sel26                                                                                      # Л58: отложенный импорт (cel_sel26 импортирует модули круга 24)
        return cel_sel26.scores26(mk, pt, f)
    if pt.ch:
        return S20.mean_places(S24.hh_scores(mk, f, pt.ch), SEL4.mom_scores(mk, f, 63))
    return S24.scores24(mk, pt, f)


def review25(mk, pt, cache=None):
    """Отбор по месяцам: (ключи, первые сессии, места по рангу [периодов × 17] (−1 — нет), ok — условие `a63` на пересмотре); cache — кэш состояний (нужен точкам круга 37 с `wp`)."""
    nq, wp = getattr(pt, "nq", 0), None                                                                       # Л59: точки круга 27 с условием `nP` — вместо `aW` (`cel_sel27.near_ok`)
    if getattr(pt, "wp", 0):                                                                                  # Л70: точки круга 37 с `wpa252` / `wpr252` — показатель по доле прибыльных дней сигнала (`cel_sel37`)
        import cel_sel37
        if getattr(pt, "q46_kind", ""):
            import cel_sel46
            wp = cel_sel46.wp_series46(mk, pt, cache)
        elif getattr(pt, "q45_kind", ""):
            import cel_sel45
            wp = cel_sel45.wp_series45(mk, pt, cache)
        elif getattr(pt, "q44_kind", ""):
            import cel_sel44
            wp = cel_sel44.wp_series44(mk, pt, cache)
        else:
            wp = cel_sel37.wp_series(mk, pt, cache)
    flags, keys, firsts, rows, oks = None if nq else SEL4.abs_flags(mk, pt.la), [], [], [], []
    for key, f in S16.first_sessions16(mk.cal["D"], "M").items():
        if getattr(pt, "wp_win", 0):
            import cel_sel38
            v = cel_sel38.wp_values(wp, f, pt)
        else:
            v = cel_sel37.wp_values(wp, f) if wp is not None else None
        unit = None
        if getattr(pt, "q46_kind", ""):
            import cel_sel46
            import cel_unit44
            unit = cel_unit44.review_quality44(mk, pt, f, wp)
            score = cel_sel46.scores46(mk, pt, f, unit['level'])
        elif getattr(pt, "q45_kind", ""):
            import cel_sel45
            import cel_unit44
            unit = cel_unit44.review_quality44(mk, pt, f, wp)
            score = cel_sel45.scores45(mk, pt, f, unit['level'])
        elif getattr(pt, "q44_kind", ""):
            import cel_sel44
            import cel_unit44
            unit = cel_unit44.review_quality44(mk, pt, f, wp)
            score = cel_sel44.scores44(mk, pt, f, unit['level'])
        else:
            score = cel_sel37.wp_rank(wp, v) if wp is not None and pt.wp == 2 else scores25(mk, pt, f)
        o, row = S16.ranking(score), np.full(M.NT, -1, dtype=np.int64)
        row[:len(o)] = o
        ok = S27.near_ok(mk, f, nq) if nq else SEL4.abs_pass(mk, f, flags)
        if wp is not None and pt.wp == 1:                                                                     # Л70: `wpa252` — дополнительно показатель определён и не ниже 0,5 (место не заменяется)
            ok = ok & (cel_sel38.wp_ok(v, pt) if getattr(pt, "wp_win", 0) else cel_sel37.wp_ok(v))
        if unit is not None:
            ok = ok & unit['ok']
        if getattr(pt, "ma", 0):                                                                              # Л62: точки круга 30 с `maW` — дополнительно закрытие выше средней за W сессий (`cel_sel30.ma_ok`)
            import cel_sel30
            ok = ok & cel_sel30.ma_ok(mk, f, pt.ma)
        if getattr(pt, "lv", 0):                                                                              # Л69: точки круга 36 с `lvQ` — дополнительно разброс не выше квантили Q по набору (`cel_sel36.lv_ok`)
            import cel_sel36
            ok = ok & cel_sel36.lv_ok(mk, f, pt.lv / 100)
        if getattr(pt, "nc", 0):                                                                            # Л66: точки круга 34 с `ncC` — места по порядку ранга среди прошедших `a63`, без связанных бумаг (`cel_sel34.nc_pick`)
            import cel_sel34
            chosen = cel_sel34.nc_pick(mk, pt, f, [int(x) for x in row[row >= 0]], ok)[0]
            row[:] = -1
            row[:len(chosen)] = chosen
        keys.append(key), firsts.append(f), rows.append(row), oks.append(ok)
    shape = (len(keys), M.NT)
    return np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape)


def ranks25(mk, pt, grid, cache=None):
    """(порядок [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17], веса — нули) для `cel_sel12._alloc`; период без первой сессии в календаре — order −1, ok истинно."""
    keys, _, order, ok = review25(mk, pt, cache)
    days = (grid // 64).astype("datetime64[D]")
    per, inv = np.unique(S16.period_key16(days, "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(per), M.NT), -1, dtype=np.int64), np.ones((len(per), M.NT), bool)
    for i, k in enumerate(per):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(per), M.NT))


def held_grid25(mk, pt, cache=None):
    """(бумаги, ключи баров, общая сетка, held [ключи × 17] — кто занимает места, множитель [ключи × 17]): n мест по рангу `ranks25`, состояния — основы (`cel_sel22.states22`)."""
    n, bs = pt.o("top"), S22.states22(mk, pt, cache)
    if getattr(pt, "quality_kind", ""):
        import cel_sel39
        bs = cel_sel39.filter_states(mk, pt, bs)
    if getattr(pt, "q40_kind", "") in ("sma", "gap"):
        import cel_sel40
        bs = cel_sel40.filter_states(mk, pt, bs)
    if getattr(pt, "q41_kind", ""):
        import cel_sel41
        bs = cel_sel41.filter_states(mk, pt, bs, cache)
    if getattr(pt, "q42_kind", ""):
        import cel_sel42
        bs = cel_sel42.filter_states(mk, pt, bs, cache)
    if getattr(pt, "q43_kind", ""):
        import cel_sel43
        bs = cel_sel43.filter_states(mk, pt, bs, cache)
    if getattr(pt, "q44_kind", ""):
        import cel_sel44
        bs = cel_sel44.filter_states(mk, pt, bs, cache)
    if getattr(pt, "q45_kind", ""):
        import cel_sel45
        bs = cel_sel45.filter_states(mk, pt, bs, cache)
    if getattr(pt, "q46_kind", ""):
        import cel_sel46
        bs = cel_sel46.filter_states(mk, pt, bs, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = ranks25(mk, pt, grid, cache)
    gate = ok[mi]
    if getattr(pt, "wk", 0):                                                                                  # Л66: точки круга 34 с `wkR` — бумага, потерявшая место при недельной проверке, до пересмотра месяца не занимает его
        import cel_sel34
        gate = gate & cel_sel34.wk_allowed(mk, pt, grid, mi, order, ok)
    held = S12._alloc(sig & gate, mi, order, n, n, False)
    if getattr(pt, "cz", 0):                                                                                  # Л69: точки круга 36 с `ce` — вход только с первого бара спокойной сессии (`cel_sel36.apply_ce`)
        import cel_sel36
        held, mul = cel_sel36.apply_ce(mk, pt, tk, keys, grid, held, mul, cache)
    return tk, keys, grid, held, mul


def positions25(mk, pt, cache=None):
    """Позиции бумаг точки P25 на общей сетке баров: вес по `cel_sel12.hold_weight` (`Nu` — 1/n на место, `S50` — 1/k, не больше 50 %) × место × множитель; сумма весов ≤ 1 проверяется."""
    if getattr(pt, "q49_a", 0):
        import cel_sel49
        return cel_sel49.positions49(mk, pt, cache)
    if getattr(pt, "q48_kind", ""):
        import cel_sel48
        return cel_sel48.positions48(mk, pt, cache)
    if getattr(pt, "q47_kind", ""):
        import cel_sel47
        return cel_sel47.positions47(mk, pt, cache)
    tk, keys, grid, held, mul = held_grid25(mk, pt, cache)
    p = S12.hold_weight(held.sum(axis=1), pt.wm, pt.o("top"))[:, None] * held * mul
    if getattr(pt, "eq", 0) or getattr(pt, "xu", 0):                                                          # Л70: точки круга 37 с `eqK` / `xuK` — веса S4x умножены на 0 в выключенные сессии / на пропуск бумаги (`cel_sel37.keep37`)
        import cel_sel37
        p = p * cel_sel37.keep37(mk, pt, tk, grid, cache)
    S12.check_leverage(p)
    result = {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}
    if getattr(pt, "q44_kind", "") or getattr(pt, "q45_kind", "") or getattr(pt, "q46_kind", ""):
        import cel_sel44
        import cel_unit44
        for t, actual in result.items():
            cel_sel44.validate_bars(mk.bars[pt.tf][t])
            cel_unit44.assert_cash44(mk.bars[pt.tf][t], actual, t)
    return result


def max_held25(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid25(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


def selection_stats25(mk, pt, cache=None, start=D.EVAL_START):
    """Статистика отбора за период оценки (с start): runs, ses, per — заходы бумаг в отбор; turn — оборот отбора (средняя доля мест, сменивших бумагу за пересмотр)."""
    n = pt.o("top")
    _, firsts, order, ok = review25(mk, pt, cache)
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
    return {"runs": runs, "ses": tot_ses / runs if runs else 0.0, "per": tot_per / runs if runs else 0.0, "turn": float(np.mean(ch)) if ch else 0.0}


if __name__ == "__main__":
    print("OK")
