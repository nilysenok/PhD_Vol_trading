"""Вид опоры → (inp, X): `inp` = (pr, X, y, off, valid, cols) в формате `c2core.matrix2`; цепочка и TR читают только его.

N — без опоры (гейт известного ответа: вход равен действующему). P — +7 столбцов. O — цель-остаток `y − ln f`, `off = ln f`, `valid` = есть опора. PO — оба.
Остаток вычитанием (а не `init_score`): форма (y, off, valid) уже заложена в закрытом `c2core.fit_one`; см. KARTOCHKA.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh1 import spec, support


def apply(vid: str, inp: tuple, X2: np.ndarray, al: pd.DataFrame | None) -> tuple:
    """(inp_вид, X_вид). `al` — опора, выровненная с `pr` (`support.align`); для N не нужна."""
    pr, _, y, off, valid, cols = inp
    if vid == spec.GATE_VID:
        return inp, X2
    if vid not in spec.VIDS:
        raise ValueError(f"вид {vid!r}")
    if al is None or len(al) != len(pr) or not al.index.equals(pr.index):
        raise support.SupportError("опора не выровнена со строками пар")
    ok = support.has(al)
    X = np.hstack([X2, support.extras(al)]) if "P" in vid else X2
    cols = list(cols) + (list(spec.EXTRA) if "P" in vid else [])
    if "O" in vid:
        lnf = np.where(ok, np.log(np.where(ok, al["f"].to_numpy(float), 1.0)), 0.0)
        return (pr, X, y - lnf, lnf, ok, cols), X
    return (pr, X, y, off, valid, cols), X
