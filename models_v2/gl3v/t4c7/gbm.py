"""`Design` GBM поверх LIN (цикл 7, ARH7 1.1, карточка h1 разд. 3, K7-8).

h = h_LIN + g(ℓ, x̃), g — деревья LightGBM со своей целью ρ_κ. LIN подгоняется первым (`lin.LinDesign.fit`), здесь он задан готовыми `LinParams`.
- Цель: ln F_train = init + s, v = ln y − ln F_train − ln m_i, κ_i = c_i/m_i по бумаге (из y/F⁰). Градиент по s: −(e^v − 1) при v ≤ ln κ_i, иначе −(κ_i − 1);
  гессиан max(e^v·1[v ≤ ln κ_i], 1e-3) (карточка).
- init = ln F⁰ + h_LIN + b_i, b_i = ln mean_{T_i}(y/(F⁰·e^{h_LIN})) — по строкам, поданным в fit (T или T_b), только в обучении; в прогноз b_i не входит (S его снимает).
- Точка сетки — число деревьев (50, 100, 200); 0 деревьев ⇒ h = h_LIN побитно (П2). Константы карточки: num_leaves 4, lr 0,02, min_data_in_leaf 500, lambda_l2 10,
  без бэггинга, feature_fraction 1, seed 42, deterministic, force_row_wise, num_threads 2.
- Входы деревьев: [ℓ, x̃] (x̃ — стандартизация T_i из LIN). Для контроля GBMp деревьям можно подать другие строки (`rows_tree`, сдвинутые входы); LIN-часть — по `rows`.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from models_v2.gl3v.t4c7.lin import LinDesign, LinParams, Rows, row_stats, std_apply, std_stats, ticker_cm

GRID = (50, 100, 200)
HESS_FLOOR = 1e-3
PARAMS = dict(num_leaves=4, learning_rate=0.02, min_data_in_leaf=500, lambda_l2=10.0, bagging_fraction=1.0, bagging_freq=0,
              feature_fraction=1.0, seed=42, deterministic=True, force_row_wise=True, num_threads=2, verbosity=-1)


@dataclass
class GbmParams:
    lin: LinParams
    n_trees: int
    booster: object = None
    std: dict = None
    b: dict = None


def grad_hess(v, lk) -> tuple:
    """Градиент и гессиан ρ_κ по сырому выходу s (v = ln y − ln F − ln m, lk = ln κ)."""
    body = v <= lk
    e = np.exp(np.minimum(v, lk))
    return -np.where(body, e - 1.0, np.exp(lk) - 1.0), np.maximum(np.where(body, e, 0.0), HESS_FLOOR)


def _objective(lny, lnm, lk):
    def obj(preds, _ds):      # preds включает init_score (проверено тестом)
        return grad_hess(lny - preds - lnm, lk)
    return obj


class GbmDesign:
    def __init__(self, lin: LinDesign = None, params: dict = None):
        self.lin = lin or LinDesign()
        self.params = dict(PARAMS if params is None else params)

    def zero(self) -> GbmParams:
        return GbmParams(self.lin.zero(), 0)

    def _tree_x(self, gp: GbmParams, rows: Rows) -> np.ndarray:
        return np.column_stack([rows.ell, std_apply(gp.std, rows.X, rows.tk)])

    def fit(self, rows: Rows, point: int, lin: LinParams, rows_tree: Rows = None) -> GbmParams:
        if point == 0:
            return GbmParams(lin, 0)
        if not np.isfinite(rows.y).all() or (rows.y <= 0).any():
            raise ValueError("fit: нужны конечные y > 0")
        rt = rows if rows_tree is None else rows_tree
        f_lin = rows.base_ln + self.lin.h(lin, rows)
        b = {u: float(np.log(np.mean(rows.y[rows.tk == u] * np.exp(-f_lin[rows.tk == u])))) for u in np.unique(rows.tk)}
        init = f_lin + np.array([b[u] for u in rows.tk])
        lnm, lk = row_stats(ticker_cm(rows), rows.tk)
        gp = GbmParams(lin, point, None, lin.std or std_stats(rows.X, rows.tk), b)
        ds = lgb.Dataset(self._tree_x(gp, rt), label=np.zeros(len(init)), init_score=init, params=self.params, free_raw_data=False)
        gp.booster = lgb.train({**self.params, "objective": _objective(np.log(rows.y), lnm, lk)}, ds, num_boost_round=point)
        return gp

    def h(self, gp: GbmParams, rows: Rows, rows_tree: Rows = None) -> np.ndarray:
        """h до S: h_LIN + g. Без деревьев — h_LIN (тот же массив). b_i в прогноз не входит."""
        hl = self.lin.h(gp.lin, rows)
        if gp.n_trees == 0:
            return hl
        x = self._tree_x(gp, rows if rows_tree is None else rows_tree)
        return hl + gp.booster.predict(x, raw_score=True, num_threads=self.params["num_threads"])
