"""H22-17: слои S4 («срез → пол → потолок → календарь») с параметрами, выбранными по закрытым парам с весом: пара дня гэпа (событие известно на день d пары) получает вес 0.

Сами слои и сетки — функции `lgbm_h22a.layers` / `lgbm_h22c.sloi` без правки; свой только выбор параметра (`pit_w`): сумма потерь закрытых пар (t⁺ ≤ d), взвешенная по строкам.
При весе 1 всем парам ряд побитно равен S4 (`lgbm_h22c.env.Env.s3`, `cap`, `cal`). Маска строится по g² строки, то есть только по событиям, известным на её собственный день d.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h22c import market, sloi as L


def pit_w(pr: Ly.Pairs, make, grid, wgt: np.ndarray, default: float) -> np.ndarray:
    """Значение сетки с минимумом взвешенной суммы QLIKE закрытых пар; ничья — меньшее; меньше `MINP` закрытых пар (без весов) — default."""
    C = np.column_stack([pr.csum(evalq.qlike(pr.y, make(v)) * wgt) for v in grid])
    return np.where(pr.n >= Ly.MINP, np.array(grid, float)[np.argmin(C, axis=1)], default)


def s4_weighted(e, f: np.ndarray, wgt: np.ndarray) -> np.ndarray:
    """S4 над рядом f; параметры w, κ, β, γ выбираются по парам с весом wgt (одна строка = одна пара)."""
    C, pr = e.C, e.pr
    w = pit_w(C.pr, lambda v: Ly.xs(f, C.la, v, C.dt), Ly.GW, wgt, 0.0)
    s2 = Ly.xs(f, C.la, w, C.dt)
    k = pit_w(C.pr, lambda v: Ly.floor(s2, v, C.g), Ly.GK, wgt, 0.0)
    s3 = Ly.floor(s2, k, C.g)
    on = e.rows_of(market.fade_mask(e.X, market.K, market.MEM, 0), False).astype(bool)
    lev = e.rows_of(e.X["L504"])
    beta = pit_w(pr, lambda b: L.cap(s3, e.codes, e.k, on, lev, b), L.GB, wgt, np.inf)
    capped = L.cap(s3, e.codes, e.k, on, lev, beta)
    gam = pit_w(pr, lambda g: L.calendar(capped, e.coef, g), L.GG, wgt, 0.0)
    return L.calendar(capped, e.coef, gam)
