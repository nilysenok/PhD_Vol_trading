"""GBM цикла 7 с настраиваемым входом деревьев для прохода `walk` (Р5-C7R): столбцы X (GBM.nr — без r) и ℓ; контроль GBMp подаёт деревьям сдвинутые строки.

Нет информативных входов (LightGBM отбрасывает все признаки: у GBMp на первых 252 сессиях бумаги входы — NaN / константа, `min_data_in_leaf` 500) ⇒ деревьев нет, h = h_LIN
(0 деревьев ≡ LIN побитно, П2): выигрыш такой точки против LIN равен нулю, правило «2 из 3» её не допускает. Любая иная ошибка LightGBM пробрасывается."""
from __future__ import annotations

import numpy as np
from lightgbm.basic import LightGBMError

from models_v2.gl3v.t4c7.gbm import GbmDesign, GbmParams
from models_v2.gl3v.t4c7.lin import std_apply


class Trees(GbmDesign):
    def __init__(self, lin, var):
        super().__init__(lin)
        self.cols, self.use_ell = var.tree_cols, var.tree_ell

    def _tree_x(self, gp, rows):
        x = std_apply(gp.std, rows.X, rows.tk)
        x = x if self.cols is None else x[:, list(self.cols)]
        return np.column_stack([rows.ell, x]) if self.use_ell else x

    def fit(self, rows, point, lin, rows_tree=None):
        try:
            return super().fit(rows, point, lin, rows_tree)
        except LightGBMError as e:
            if "num_features" not in str(e):
                raise
            return GbmParams(lin, 0)
