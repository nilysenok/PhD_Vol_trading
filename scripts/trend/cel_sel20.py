"""Т-009, Л50: ранги круга 20 (CEL_KARTOCHKA.md, «Круг 20 — сетка разработки», объявлена 08.12.2026 до счёта) — `fdW` (Г34), `crW` и `cf63` (Г35), `erW` (Г36). Остальное — прежнее: состояния S4u / S3x (`cel_sel19.states19`),
три места по рангу, условие абсолютного моментума `a63` (`cel_sel4.abs_pass`), пересмотр в первую сессию месяца. Только прошлое: ранг — по закрытиям строго до первой сессии периода (`cel_sel4.before`), условие — по
флагу последней завершённой сессии. Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение в счёте позиций (`cel_sel12.check_leverage`).

fdW. (число сессий с C[k] > C[k−1] − число сессий с C[k] < C[k−1]) / W по k = i−W+1 … i, i — последняя сессия строго раньше пересмотра; i < W — бумага в ранг не входит. Равные закрытия не считаются ни ростом, ни падением.
erW. |C[i] − C[i−W]| / Σ|C[k] − C[k−1]| по тем же k (цена закрытия, не логарифм); сумма нулевая или i < W — бумага в ранг не входит. Модуль в числителе, как в карточке: сильное падение даёт высокий ранг, его отсекает условие `a63`.
crW. Среднее двух перцентильных мест: обычного моментума за 63 сессии и остаточного `rbW` (`cel_sel19.resid_scores`). cf63 — обычного моментума и `fd63`. Место — среди бумаг, у которых есть ОБА значения
  (иначе бумага в ранг не входит): (число бумаг со строго меньшим значением + (число равных − 1) / 2) / (n − 1), от 0 (худшая) до 1 (лучшая); n = 1 — 0,5.
Равные значения ранга — порядок списка бумаг (`cel_sel16.ranking`, устойчивая сортировка), как у прежних рангов."""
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
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402


def fd_of(c, i, w):
    """Непрерывность: (сессий с ростом − сессий с падением закрытия) / w за w сессий по i включительно; нет w+1 закрытий — −inf."""
    if i < w:
        return -np.inf
    d = np.diff(c[i - w:i + 1])
    return float((d > 0).sum() - (d < 0).sum()) / w


def er_of(c, i, w):
    """Прямолинейность: |c[i] − c[i−w]| / Σ|дневных изменений| за w сессий; нет истории или нулевой путь — −inf."""
    if i < w:
        return -np.inf
    path = float(np.abs(np.diff(c[i - w:i + 1])).sum())
    return abs(float(c[i] - c[i - w])) / path if path > 0 else -np.inf


def per_ticker(mk, f, w, fn):
    """Счёт fn(закрытия, i, w) по 17 бумагам на пересмотре f (i — последняя сессия строго раньше f); нет бумаги — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is not None:
            r[j] = fn(b.c, SEL4.before(b.days, f), w)
    return r


def pct_places(x, valid):
    """Перцентильные места значений x среди бумаг valid: (строго меньших + (равных − 1) / 2) / (n − 1); n = 1 — 0,5; вне valid — NaN."""
    out, v = np.full(len(x), np.nan), np.asarray(x)[valid]
    n = len(v)
    if n == 0:
        return out
    lo, eq = (v[None, :] < v[:, None]).sum(axis=1), (v[None, :] == v[:, None]).sum(axis=1)
    out[valid] = 0.5 if n == 1 else (lo + (eq - 1) / 2) / (n - 1)
    return out


def mean_places(a, b):
    """Среднее перцентильных мест двух счётов среди бумаг с конечными обоими значениями; остальные — −inf (в ранг не входят)."""
    valid = np.isfinite(a) & np.isfinite(b)
    r = np.full(len(a), -np.inf)
    r[valid] = (pct_places(a, valid)[valid] + pct_places(b, valid)[valid]) / 2
    return r


def score_vector(mk, f, code):
    """Счёт ранга `code` (fdW | erW | crW | cf63) по 17 бумагам на пересмотре f: данные до последней сессии строго раньше f; нет истории — −inf."""
    kind, w = code[:2], int(code[2:])
    if kind == "fd":
        return per_ticker(mk, f, w, fd_of)
    if kind == "er":
        return per_ticker(mk, f, w, er_of)
    mom = SEL4.mom_scores(mk, f, 63)
    return mean_places(mom, S19.resid_scores(mk, f, w) if kind == "cr" else per_ticker(mk, f, w, fd_of))


def review20(mk, pt):
    """Отбор по месяцам пересмотра: (ключи, первые сессии, порядок бумаг по рангу `pt.rn` [месяцев × 17] (−1 — нет), ok [месяцев × 17] — условие абсолютного моментума на пересмотре)."""
    flags = SEL4.abs_flags(mk, pt.la)
    keys, firsts, rows, oks = [], [], [], []
    for key, f in S16.first_sessions16(mk.cal["D"], "M").items():
        row = np.full(M.NT, -1, dtype=np.int64)
        o = S16.ranking(score_vector(mk, f, pt.rn))
        row[:len(o)] = o
        keys.append(key), firsts.append(f), rows.append(row), oks.append(SEL4.abs_pass(mk, f, flags))
    shape = (len(keys), M.NT)
    return np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape)


def month_ranks20(mk, pt, grid):
    """(порядок [месяцев × 17], индекс месяца по ключам сетки, ok [месяцев × 17], веса — нули) для `cel_sel12._alloc`."""
    keys, _, order, ok = review20(mk, pt)
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(S16.period_key16(days, "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool)
    for i, k in enumerate(mon):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(mon), M.NT))


def selection_runs20(mk, pt, start=D.EVAL_START):
    """Заходы бумаг в отбор за период оценки (как `cel_sel19.selection_runs19`, места — по рангу круга 20): {runs, ses, per}."""
    keys, firsts, order, ok = review20(mk, pt)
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


def triple_match(mk, pt, start=D.EVAL_START):
    """Совпадение тройки ранга точки с тройкой обычного ранга (доходность за 63 сессии) по месяцам пересмотра с start (до условия `a63`): {months, full — доля месяцев, где тройки одинаковы, two — доля месяцев,
    где общих бумаг ровно две}; месяц, где в одном из рангов меньше трёх бумаг, не считается."""
    n, full, two, months = pt.o("top"), 0, 0, 0
    for _, f in S16.first_sessions16(mk.cal["D"], "M").items():
        if np.datetime64(f, "D") < np.datetime64(start.date()):
            continue
        new, old = S16.ranking(score_vector(mk, f, pt.rn)), S16.ranking(SEL4.mom_scores(mk, f, 63))
        if len(new) < n or len(old) < n:
            continue
        common = len(set(new[:n]) & set(old[:n]))
        months, full, two = months + 1, full + (common == n), two + (common == n - 1)
    return {"months": months, "full": full / months if months else 0.0, "two": two / months if months else 0.0}


def held_grid20(mk, pt, cache=None):
    """(бумаги, ключи баров бумаг, общая сетка ключей, held [ключи × 17] — кто занимает места, множитель [ключи × 17]): три места по рангу `month_ranks20`, состояния — `cel_sel19.states19`."""
    n, bs = pt.o("top"), S19.states19(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = month_ranks20(mk, pt, grid)
    return tk, keys, grid, S12._alloc(sig & ok[mi], mi, order, n, n, False), mul


def positions20(mk, pt, cache=None):
    """Позиции бумаг точки P20 на общей сетке баров: вес места `cel_sel18.place_weight` × место × множитель; сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul = held_grid20(mk, pt, cache)
    p = S18.place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held20(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid20(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


if __name__ == "__main__":
    assert fd_of(np.array([1.0, 2, 3, 2, 2, 5]), 5, 5) == 0.4 and er_of(np.array([1.0, 2, 3, 2, 2, 5]), 5, 5) == 4 / 6
    x = np.array([3.0, 1.0, 2.0, 2.0])
    assert list(pct_places(x, np.ones(4, bool))) == [1.0, 0.0, 0.5, 0.5] and np.isinf(mean_places(x, np.array([1.0, 2, -np.inf, 3])))[2]
    print("OK")
