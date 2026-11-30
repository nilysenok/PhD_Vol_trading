"""Р7-C12, K12-1: годовой проход деревьев под процедурой R цикла 12 — `walk10.walk_g(kind="gbm")` с одним добавлением: параметры LightGBM передаются аргументом `params` (нужны `monotone_constraints` у HGTMb и HGMb;
`walk10` не правится, `form10.GBM_P` не подменяется — подмена модульной переменной оставалась бы в процессе, классы № 43, 52, 110).

Всё остальное — как в `walk10.walk_g`: переоценка 1 января Y по парам t⁺ < 1.1.Y (`W.closed`), включение года — пул не короче `MIN_DATES` дат, блоки валидации — `W.blocks_of` с `RSpec(embargo=h)` ЯВНО (№ 99, 228),
правило `decide_mean` (≥ 2 из 3 блоков, наибольший средний выигрыш, ничья — более сильное сжатие, т.е. меньше деревьев), 0 деревьев — всегда в сетке (g ≡ 0 побитно), веса строк 1/n_i, g = clip(сумма деревьев, ±1,5).
Вложение (известный ответ, разд. 3 п. 1 карточки): со списком входов HG (13) и `params = GBM_P` ряд совпадает с `walk10.walk_g` побитно — проверяют тест и расчёт (`ser12`, ряд `HGr`). Ничего не пишет."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK
from models_v2.gl3v.t4c7 import walk as W

GBM_P = F.GBM_P
TREES = F.TREES


def _pred(X, tk, off, y, T, trees, params):
    """{n: ln F на всех строках} — обучение на строках T (до max(trees) деревьев), оценка по первым n."""
    ds = lgb.Dataset(np.asarray(X[T], float), np.asarray(y[T], float), weight=F.weights(tk[T]), init_score=np.asarray(off[T], float), free_raw_data=False)
    bst = lgb.train(params, ds, num_boost_round=int(max(trees)))
    return {n: off + F.gbm_g(bst, X, n) for n in trees}


def walk_g(d, tp, tk, y, off, X, h: int, years, params: dict | None = None, min_dates: int = WK.MIN_DATES) -> tuple:
    """-> (ln F на всех строках, [снимок года]); строки вне `years` и годы без точки — ln F = off побитно."""
    params = GBM_P if params is None else params
    d, tp, tk, y, off, X = (np.asarray(a) for a in (d, tp, tk, y, off, X))
    eta, snaps = off.astype(float).copy(), []
    keys = tuple(1.0 / n for n in TREES)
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
            out = _pred(X, tk, off, y, T, TREES, params)
            for k, c in zip(keys, TREES):
                snap["G"][k].append(W.m17(y[V], out[c][V], tk[V]) - base)
        key, w = WK.decide_mean(snap["G"], keys, W.RSpec().rule_k)
        snap["won"] = int(w[key]) if key else 0
        if key:
            n = TREES[keys.index(key)]
            te = WK._year_rows(d, Y)
            snap["point"] = float(n)
            eta[te] = _pred(X, tk, off, y, P, (n,), params)[n][te]
    return eta, snaps
