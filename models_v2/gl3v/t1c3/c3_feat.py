"""T1 цикл 3: регрессоры HAR-C и контроля. Остальные cfg — как цикл 2 (c2_feat). t1/*, t1c2/* не правятся."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c2 import c2_feat
from models_v2.gl3v.t1c3 import c3_spec


def harc_block(p: pd.DataFrame) -> tuple:
    """(ln C_d, ln C_w, ln C_m; ok; число значений C <= 0): первые три столбца HAR-CJ в долях (t1.feat.k6d_block), окна d0."""
    X, ok, nbad = feat.k6d_block(p, "d0")
    return X[:, :3], ok, nbad


def rv_cols(p: pd.DataFrame) -> np.ndarray:
    """ln RV_d, ln RV_w, ln RV_m, окна d0 (как в K6x0)."""
    d, w, m = feat.rv_block(p, "d0")
    return feat.lg(np.column_stack([d, w, m]))


def build(p: pd.DataFrame, cfg: dict) -> tuple:
    """(X без константы, ok). harc — ln C; harc_sh — ln RV + поправка (ln C − ln RV), сдвинутая на 22 строки внутри бумаги;
    остальные jump — цикл 2 (c2_feat.build)."""
    kind = cfg.get("jump")
    if kind not in ("harc", "harc_sh"):
        return c2_feat.build(p, cfg)
    if cfg.get("timing") != "d0":
        raise ValueError("HAR-C определена для окон d0")
    C, ok, _ = harc_block(p)
    if kind == "harc":
        return C, ok
    R = rv_cols(p)
    D = c2_feat.shift_cols(C - R, p, [0, 1, 2])
    return R + D, ok


def n_c_nonpositive(p: pd.DataFrame) -> int:
    """Число строк с C_d <= 0 (RV − J), для раскрытия (Д4) в отчёте."""
    rv = feat.rv_pos(p)[0]
    return int(((rv - p["jump"].fillna(0.0)) <= 0).sum())
