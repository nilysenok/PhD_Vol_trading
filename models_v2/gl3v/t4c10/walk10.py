"""Р7-K10, K10-2: годовой проход под процедурой R (ARH10 разд. 1.3; карточка h1 разд. 3): переоценка 1 января Y по парам с t⁺ < 1.1.Y (`t4c7.walk.closed`, не «закрыто + 1»).

Включение — пул не короче `MIN_DATES` дат d (↺ карточка пишет 252, но у h1 в 2017 году 251 дата с t⁺ < 1.1.2018, у h22 — 230, и ARH10 разд. 1.3 требует активный 2018 год; просмотр `e1_resid.py` брал 200;
взято 200 как в просмотре, число дат пула печатается и хранится в снимках). Блоки валидации — `t4c7.walk.blocks_of` с `RSpec(embargo=h)` ЯВНО (№ 99, 228): 3 последних по min(84, ⌊n/6⌋) дат t⁺, T_b — пары с t⁺ раньше
первой даты d блока минус h сессий, V_b ∉ T_b. Выбор точки — `decide_mean` (правило карточки: ≥ 2 из 3 блоков, из допущенных — наибольший средний выигрыш, ничья — более сильное сжатие; блоки и пул — `t4c7.walk`). Валидация — обычная QLIKE в М17-свёртке на итоге
ln F = опора + g против g ≡ 0 (G = потеря − потеря опоры, минус — выигрыш). Итоговая подгонка — на всём пуле года. Год без допущенной точки или с коротким пулом — g ≡ 0 побитно.
LIN: сетка λ из `form10.LAMS` (стандартизация по бумаге на T_b), GBM: деревья `form10.TREES` (обучение на максимуме, оценка по первым n; ключ решения 1/n — больше ключ, больше сжатие)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c10 import form10 as F
from models_v2.gl3v.t4c7 import walk as W

MIN_DATES = 200


def decide_mean(G: dict, keys: tuple, min_w: int = 2) -> tuple:
    """Правило карточки (ARH10 разд. 1.3): точка допущена, если лучше g ≡ 0 минимум в `min_w` блоках (G < 0); из допущенных — наибольший СРЕДНИЙ выигрыш (наименьшее среднее G), ничья — более сильное сжатие
    (`keys` — от сильного сжатия к слабому). Допущенных нет — (0.0, w): g ≡ 0. Не `PR.decide` (там «больше выигранных блоков, ничья — больший λ» дало бы λ = 10 во всех годах, ↺ раскрыто в отчёте)."""
    w = {k: int(sum(g < 0 for g in G[k])) for k in keys}
    ok = [k for k in keys if w[k] >= min_w]
    return (min(ok, key=lambda k: (float(np.mean(G[k])), keys.index(k))) if ok else 0.0), w


def _year_rows(d, Y: int) -> np.ndarray:
    return (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))


def _pred_lin(X, tk, off, y, T, lams):
    """{λ: ln F на всех строках} по обучению на строках T (стандартизация по T)."""
    Z = F.std_apply(X, tk, F.std_fit(X[T], tk[T]))
    w = F.weights(tk[T])
    return {lam: off + F.lin_g(Z, F.lin_fit(Z[T], off[T], y[T], w, lam)) for lam in lams}


def _pred_gbm(X, tk, off, y, T, trees):
    bst = F.gbm_fit(X[T], y[T], F.weights(tk[T]), off[T], max(trees))
    return {n: off + F.gbm_g(bst, X, n) for n in trees}


def walk_g(d, tp, tk, y, off, X, h: int, kind: str, years, min_dates: int = MIN_DATES) -> tuple:
    """-> (ln F на всех строках, [снимок года]); строки вне `years` и годы без точки — ln F = off побитно. kind: "lin" | "gbm"."""
    d, tp, tk, y, off, X = (np.asarray(a) for a in (d, tp, tk, y, off, X))
    eta, snaps = off.astype(float).copy(), []
    keys = F.LAMS if kind == "lin" else tuple(1.0 / n for n in F.TREES)
    pred = _pred_lin if kind == "lin" else _pred_gbm
    cand = F.LAMS if kind == "lin" else F.TREES
    for Y in years:
        P = W.closed(tp, np.datetime64(f"{Y}-01-01"))
        nd = len(np.unique(d[P]))
        snap = dict(year=int(Y), active=False, point=0.0, won=0, n_dates=nd, n_pairs=len(P), G={k: [] for k in keys})
        snaps.append(snap)
        if nd < min_dates:
            continue
        snap["active"] = True
        for T, V in W.blocks_of(d, tp, P, W.RSpec(embargo=h)):
            base = W.m17(y[V], off[V], tk[V])
            out = pred(X, tk, off, y, T, cand)
            for k, c in zip(keys, cand):
                snap["G"][k].append(W.m17(y[V], out[c][V], tk[V]) - base)
        key, w = decide_mean(snap["G"], keys, W.RSpec().rule_k)
        snap["won"] = int(w[key]) if key else 0
        if key:
            n = cand[keys.index(key)]
            te = _year_rows(d, Y)
            snap["point"] = float(n)
            eta[te] = pred(X, tk, off, y, P, (n,))[n][te]
    return eta, snaps


def point_of(snap: dict) -> str:
    """Точка R года для печати: λ или число деревьев; 0 — g ≡ 0 или год не включён."""
    return f"{snap['point']:g}" if snap["active"] else "—"
