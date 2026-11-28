"""Р5-C7D, K7-6: медленные блоки C7 h = 22 (карточка `C7_CARD_h22.md` разд. 3) — строго PIT: окна кончаются днём d. Без QLIKE.

- ER22 (ẽr^m) — среднее `xD` склада M10 по 22 сессиям d − 21…d, не меньше 15 значений;
- ROB22 (x̃Ws^m) — то же для `xWs`;
- CMP22 (x_s) — logit ŝ_c,d, доля рыночной части за 22 сессии d − 21…d (`feat_h5.cmp_block`).
Стандартизация — по T_i бумаги (`FE.standardize`, n_std = 3, ddof = 1, ±4, NaN → 0, Д4). Контроль к2 — блоки по 66 сессий (втрое длиннее окна признака), без `np.roll`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h5 as F5

COLS22 = ("er", "ws", "xs")
AGG22 = {"er": "xD", "ws": "xWs"}
WIN, MIN_N, BLK = 22, 15, 66
BLOCKS22 = {"ER22": ("er",), "ROB22": ("ws",), "CMP22": ("xs",)}


def blocks22(fr: pd.DataFrame, store: pd.DataFrame, cp: pd.DataFrame) -> pd.DataFrame:
    """Сырые блоки на строках кадра `fr` (столбцы ticker, date, COLS22); индекс как у `fr`."""
    out = fr[["ticker", "date"]]
    xs = F5.cmp_block(cp)[["ticker", "date", "xs"]]
    for t in (F5.agg_block(store, AGG22, WIN, MIN_N), xs):
        out = out.merge(t, on=["ticker", "date"], how="left", validate="one_to_one")
    out.index = fr.index
    return out[["ticker", "date", *COLS22]]


def design22(B: pd.DataFrame, mask_T: np.ndarray) -> np.ndarray:
    """Матрица LIN (n, 3): x̃ по T_i бумаги (все три столбца стандартизуются)."""
    return FE.standardize(B[list(COLS22)].to_numpy(float), B["ticker"].to_numpy(), mask_T, n_std=len(COLS22))


def shift252(X: np.ndarray, tk: np.ndarray) -> np.ndarray:
    """Контроль LINk: сдвиг на 252 сессии бумаги без переноса."""
    return FE.shift_block(X, tk, 252)


def perm66(X: np.ndarray, tk: np.ndarray, seed: int) -> np.ndarray:
    """Контроль к2: блоки по 66 сессий внутри бумаги переставлены (все столбцы вместе)."""
    return FE.perm_block(X, tk, seed, BLK)
