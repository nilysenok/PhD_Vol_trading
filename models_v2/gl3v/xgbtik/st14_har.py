"""Опора круга 6 (карточка, запись «до счёта круга 6 (Т18)»): опора Т17о (1, ln d0, ln w0, ln m0, sn0, v0) с границами объёма; у «gp» ещё и пол Т17п.

Компоненты d0, w0, m0, sn0, v0 — `st12_har.components` (по строкам своей бумаги, до любой обрезки). Границы: [min, max] значений v0 ОБУЧАЮЩИХ строк модели
(маска обучения той модели, что прогнозирует: tune_train — для модели настройки, final_train — для итоговой; своя бумага, свой якорь). Строки ВАЛИДАЦИИ и ПРОГНОЗА перед
расчётом опоры ограничиваются этими границами с обеих сторон; обучающие строки (МНК опоры, обучение деревьев) не меняются: границы — только при прогнозе опоры.
Вариант g — состав Т17о без пола; gp — то же и пол Т17п (1-й процентиль d0 обучающих строк модели → к d0, w0, m0 и к цели оценки опоры; как в `st12_har`).
Замена опоры при непригодных регрессорах — как в Т13 (среднее исходного ln RV обучающих строк). Чистые функции без чтения файлов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .consts import EPS
from .st7_har import MIN_ROWS
from .st12_har import components, design, floor_of, usable  # noqa: F401  (components — для ячейки и тестов)

VARS = ("g", "gp")


def bounds_of(df: pd.DataFrame) -> tuple:
    """(min, max) конечных v0 строк df — вызывается ТОЛЬКО на обучающих строках модели; пусто — без границ."""
    v = df["v0"].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.min()), float(v.max())) if len(v) else (-np.inf, np.inf)


def clipped(df: pd.DataFrame, bounds: tuple) -> pd.DataFrame:
    """Копия df, где v0 ограничен [min, max] с обеих сторон (пропуск остаётся пропуском)."""
    lo, hi = bounds
    return df.assign(v0=df["v0"].clip(lower=lo, upper=hi))


def n_outside(df: pd.DataFrame, bounds: tuple) -> int:
    """Число строк df, у которых v0 вне границ (их и задевает ограничение)."""
    v, (lo, hi) = df["v0"].to_numpy(dtype=float), bounds
    return int(((v < lo) | (v > hi)).sum())


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray, var: str) -> tuple:
    """(коэффициенты МНК по пригодным строкам маски или None, если их меньше MIN_ROWS; пол по строкам маски или None). y — исходный ln(RV + EPS); обучение без границ."""
    d = df[mask]
    floor = floor_of(d, "p") if var == "gp" else None
    ok = usable(d, "o", floor)
    if int(ok.sum()) < MIN_ROWS:
        return None, floor
    yt = np.asarray(y, dtype=float)[mask]
    if floor is not None:  # пол цели оценки: ln(max(RV, пол) + EPS)
        yt = np.maximum(yt, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)
    coef, *_ = np.linalg.lstsq(design(d, "o", floor)[ok], yt[ok], rcond=None)
    return coef, floor


def predict(df: pd.DataFrame, fitted: tuple, fallback: float, bounds: tuple) -> np.ndarray:
    """Опора строк df: v0 ограничен bounds, пол — тот, что из обучения; непригодная строка — fallback; результат конечен."""
    coef, floor = fitted
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    d = clipped(df, bounds)
    ok = usable(d, "o", floor)
    out[ok] = design(d, "o", floor)[ok] @ coef
    return out
