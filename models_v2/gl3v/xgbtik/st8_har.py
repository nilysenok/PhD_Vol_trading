"""Опора круга 2 (карточка, запись «блок владельца X-011; до счёта круга 2 (Т14)», ступень Т14й): МНК ln RV_{t+h} на 1, ln rv_d, ln rv_w, ln rv_m
и, при `with_j`, j_t = jump_t / rv_d_t (доля скачка; при rv_d ≤ 0, пропуске rv_d, нечисловом jump или нечисловом частном j = 0).

Чистые функции без чтения файлов; пригодность строки (x > 0 и конечны) — как в `st7_har` (j пригодность не меняет: j всегда конечна).
Без `with_j` результат совпадает с `st7_har` побитно (те же столбцы, тот же `lstsq`). Файл `st7_har.py` не меняется.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .st7_har import MIN_ROWS, design as design_har, usable


def jshare(df: pd.DataFrame) -> np.ndarray:
    """j_t = jump_t / rv_d_t строки t (тот же день, без сдвигов); недопустимое — 0, результат всегда конечен."""
    jump, rd = df["jump"].to_numpy(dtype=float), df["rv_d"].to_numpy(dtype=float)
    ok = np.isfinite(rd) & (rd > 0) & np.isfinite(jump)
    with np.errstate(all="ignore"):
        j = np.where(ok, jump / np.where(ok, rd, 1.0), 0.0)
    return np.where(np.isfinite(j), j, 0.0)


def design(df: pd.DataFrame, with_j: bool) -> np.ndarray:
    """[1, ln rv_d, ln rv_w, ln rv_m] и, при with_j, пятый столбец j."""
    x = design_har(df)
    return np.column_stack([x, jshare(df)]) if with_j else x


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray, with_j: bool):
    """Коэффициенты МНК по пригодным строкам маски; None, если их меньше MIN_ROWS."""
    d = df[mask]
    ok = usable(d)
    if int(ok.sum()) < MIN_ROWS:
        return None
    coef, *_ = np.linalg.lstsq(design(d, with_j)[ok], np.asarray(y)[mask][ok], rcond=None)
    return coef


def predict(df: pd.DataFrame, coef, fallback: float, with_j: bool) -> np.ndarray:
    """Опора строк df: x·coef на пригодных строках, иначе fallback; результат конечен."""
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    ok = usable(df)
    out[ok] = design(df, with_j)[ok] @ coef
    return out
