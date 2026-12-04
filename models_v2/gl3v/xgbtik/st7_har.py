"""Опора Т13 (карточка, запись 04.12.2026 18:42): линейная HAR своей бумаги, МНК ln RV_{t+h} ~ 1 + ln(rv_d) + ln(rv_w) + ln(rv_m).

Чистые функции без чтения файлов. Строка с x ≤ 0, пропуском или inf хотя бы в одном из трёх признаков в регрессию не входит; опора такой строки —
`fallback` (среднее ln RV обучающей части той модели, что прогнозирует). Коэффициенты оцениваются ТОЛЬКО на строках маски `mask` (обучение модели),
для остальных строк (валидация, прогнозный год) опора — предсказание по этим коэффициентам.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HAR = ("rv_d", "rv_w", "rv_m")
MIN_ROWS = 10  # меньше пригодных строк — регрессии нет, опора = fallback


def _x(df: pd.DataFrame) -> np.ndarray:
    return df[list(HAR)].to_numpy(dtype=float)


def usable(df: pd.DataFrame) -> np.ndarray:
    """Строки, где все три признака конечны и > 0."""
    x = _x(df)
    return np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)


def design(df: pd.DataFrame) -> np.ndarray:
    """Матрица [1, ln rv_d, ln rv_w, ln rv_m]; на непригодных строках — заглушка (их отбрасывает вызывающий)."""
    x, ok = _x(df), usable(df)
    lx = np.log(np.where(ok[:, None], x, 1.0))
    return np.column_stack([np.ones(len(df)), lx])


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray):
    """Коэффициенты МНК (4 числа) по пригодным строкам маски; None, если их меньше MIN_ROWS."""
    d = df[mask]
    ok = usable(d)
    if int(ok.sum()) < MIN_ROWS:
        return None
    coef, *_ = np.linalg.lstsq(design(d)[ok], np.asarray(y)[mask][ok], rcond=None)
    return coef


def predict(df: pd.DataFrame, coef, fallback: float) -> np.ndarray:
    """Опора строк df: x·coef на пригодных строках, иначе fallback; результат конечен."""
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    ok = usable(df)
    out[ok] = design(df)[ok] @ coef
    return out
