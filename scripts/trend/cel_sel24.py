"""Т-009, Л56: правила круга 24 (CEL_KARTOCHKA.md, «Круг 24 — сетка разработки», объявлена 08.12.2026 до счёта) — число мест `top4`, `top5` (Г45), ранг по близости к годовому максимуму `hhW` (Г46), не больше
одной бумаги на отрасль `sx1` (Г47). Остальное — прежнее: состояния S4u / S3x (`cel_sel22.states22`, без правил — основа), условие `a63` (`cel_sel4`), пересмотр отбора в первую сессию месяца.
Только прошлое: ранг и условие абсолютного моментума — по данным ДО первой сессии периода пересмотра (`cel_sel4.before`); состояние s[t] — позиция после закрытия бара t. Плеча нет: вес места — 1/n при n
местах (`cel_sel18.place_weight`), сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение `cel_sel12.check_leverage`.

top4, top5. Мест n = 4 или 5 вместо трёх: первые n бумаг ранга, вес места 1/n, условие `a63` и места в деньгах — как у основы (непрошедшая или без сигнала бумага место не отдаёт).
hhW. Счёт бумаги на пересмотре f: закрытие последней сессии строго раньше f, делённое на наибольшее закрытие за W сессий по ту же сессию включительно (`SEL4.before`, окно W сессий: последняя прошлая
  и W − 1 перед ней; закрытие — `Bars.c` дневных баров, как у ранга по доходности); история короче W сессий — −inf (в ранг не входит). Равный счёт (несколько бумаг на максимуме = 1) — по порядку списка бумаг.
sx1. Из полного ранга берутся сверху вниз n бумаг, не повторяя отрасль (`INDUSTRY`, `cel_grid24`): бумага, чья отрасль уже занята среди взятых, пропускается (даже если взятая не пройдёт `a63`); затем
  условие `a63` — как у основы (место не прошедшей — в деньгах). Доля пересмотров, на которых ограничение сменило состав n мест (до `a63`), — `chg`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid24 as G24  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel22 as S22  # noqa: E402


# ───────────── ранг ─────────────
def hh_scores(mk, f, w):
    """Счёт `hhW` по 17 бумагам на дату f: закрытие последней сессии до f / наибольшее закрытие за w сессий по неё включительно; история короче w сессий (или нет бумаги) — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = SEL4.before(b.days, f)
        if i >= w - 1:
            r[j] = b.c[i] / np.max(b.c[i - w + 1:i + 1])
    return r


def scores24(mk, pt, f):
    """Счёт ранга в день f: `hhW` при pt.hh, иначе доходность за 63 сессии (`cel_sel16.scores16`)."""
    return hh_scores(mk, f, pt.hh) if pt.hh else S16.scores16(mk, pt, f)


def pick_industry(order, n, industry=G24.INDUSTRY):
    """Первые n бумаг ранга order (номера бумаг) сверху вниз; бумага пропускается, если её отрасль уже занята среди взятых."""
    out, used = [], set()
    for j in order:
        a = industry[D.TICKERS[j]]
        if a not in used:
            out.append(int(j))
            used.add(a)
            if len(out) == n:
                break
    return out


def places24(order, pt):
    """Места по рангу order: при `sx1` — `pick_industry`, иначе все (места — первые n)."""
    return pick_industry(order, pt.o("top")) if pt.sx else list(order)


def choose24(order, ok, pt):
    """Места точки по полному рангу order и условию `a63` (ok [17]): ограничение по отрасли — ДО условия (ok здесь не смотрится: не прошедшая `a63` бумага, взятая в места, место держит в деньгах)."""
    return places24(order, pt)


# ───────────── отбор ─────────────
def review24(mk, pt):
    """Отбор по месяцам: (ключи, первые сессии, места [периодов × 17] (−1 — нет), ok — условие `a63`, chg [периодов] — ограничение по отрасли сменило состав n мест (до `a63`; без `sx1` — нули))."""
    flags, n = SEL4.abs_flags(mk, pt.la), pt.o("top")
    keys, firsts, rows, oks, chg = [], [], [], [], []
    for key, f in S16.first_sessions16(mk.cal["D"], "M").items():
        full, ok = S16.ranking(scores24(mk, pt, f)), SEL4.abs_pass(mk, f, flags)
        o = choose24(full, ok, pt)
        row = np.full(M.NT, -1, dtype=np.int64)
        row[:len(o)] = o
        keys.append(key), firsts.append(f), rows.append(row), oks.append(ok), chg.append(set(o[:n]) != set(full[:n]))
    shape = (len(keys), M.NT)
    return (np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape), np.array(chg, dtype=bool))


def ranks24(mk, pt, grid):
    """(порядок [периодов × 17], индекс периода по ключам сетки, ok [периодов × 17], веса — нули) для `cel_sel12._alloc`; период без первой сессии в календаре — order −1, ok истинно."""
    keys, _, order, ok, _ = review24(mk, pt)
    days = (grid // 64).astype("datetime64[D]")
    per, inv = np.unique(S16.period_key16(days, "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(per), M.NT), -1, dtype=np.int64), np.ones((len(per), M.NT), bool)
    for i, k in enumerate(per):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(per), M.NT))


# ───────────── места и позиции ─────────────
def held_grid24(mk, pt, cache=None):
    """(бумаги, ключи баров, общая сетка, held [ключи × 17] — кто занимает места, множитель [ключи × 17]): n мест по рангу `ranks24`, состояния — основы (`cel_sel22.states22`)."""
    n, bs = pt.o("top"), S22.states22(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = ranks24(mk, pt, grid)
    return tk, keys, grid, S12._alloc(sig & ok[mi], mi, order, n, n, False), mul


def positions24(mk, pt, cache=None):
    """Позиции бумаг точки P24 на общей сетке баров: вес места 1/n (`cel_sel18.place_weight`) × место × множитель; сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul = held_grid24(mk, pt, cache)
    p = S18.place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held24(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid24(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


def selection_stats24(mk, pt, cache=None, start=D.EVAL_START):
    """Статистика отбора за период оценки (с start): runs, ses, per — заходы бумаг в отбор; turn — оборот отбора (средняя доля мест, сменивших бумагу за пересмотр); chg — доля пересмотров, на которых
    ограничение по отрасли сменило состав мест (до `a63`; у точек без `sx1` — 0)."""
    n = pt.o("top")
    keys, firsts, order, ok, chg = review24(mk, pt)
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
    return {"runs": runs, "ses": tot_ses / runs if runs else 0.0, "per": tot_per / runs if runs else 0.0, "turn": float(np.mean(ch)) if ch else 0.0, "chg": float(chg[use].mean()) if use.any() else 0.0}


if __name__ == "__main__":
    assert pick_industry([0, 1, 2, 3, 4], 3, {D.TICKERS[j]: a for j, a in enumerate("aabbc")}) == [0, 2, 4]
    print("OK")
