"""Опора круга 7, лист Л4 (карточка, запись «блок X-021 … до счёта круга 7»): степенная опора Т20л и окно оценки 5,5 года (Т20л, Т20ок).

Т20л: МНК RV_{t+h}^λ на 1, d0^λ, w0^λ, m0^λ, J_t^λ, J_{t−1}^λ, J_{t−5}^λ (λ = 0,625) по строкам своей бумаги, окно оценки — 5,5 года до первого дня периода модели;
прогноз вне [min, max] цели обучения (RV^λ пригодных строк) или не конечный — среднее этой цели; затем F = ẑ^(1/λ), опора = ln(max(F, EPS)). Спецификация и фильтр — как у
HAR-J K11.Jl15 (`harj_pod/pd_dvizhok.py`), без эмбарго HAR-J. Скачки J — столбцы матрицы `jump` (день t), `jump_lag1` (t−1), `jump_lag5` (t−5): проверено на данных (тест `st18_real`).
Строка с нечисловым или отрицательным регрессором в МНК не входит; её прогноз — не конечный → среднее цели. Меньше MIN_ROWS пригодных строк — регрессии нет, опора = fallback
(среднее ln(RV + EPS) строк окна). Окно: дата t строки не раньше «первый день периода модели − 66 месяцев»; цели обучающих строк закрыты до этого дня (маски `windows.split`).
Т20ок — опора Т18gp12 (`st14_har`), оценённая по строкам того же окна (МНК, пол d0 и границы v0 — по строкам окна). Чистые функции без чтения файлов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .consts import EPS
from .st7_har import MIN_ROWS

LAM = 0.625
WINDOW_MONTHS = 66  # 5,5 года
JCOLS = ("jump", "jump_lag1", "jump_lag5")  # J_t, J_{t−1}, J_{t−5}
COMP = ("d0", "w0", "m0")
REGS = COMP + JCOLS


def window_start(first_day) -> pd.Timestamp:
    """Начало окна оценки: первый день периода модели минус 5,5 года (66 месяцев)."""
    return pd.Timestamp(first_day) - pd.DateOffset(months=WINDOW_MONTHS)


def window_mask(dates, first_day, months: int = WINDOW_MONTHS) -> np.ndarray:
    """Строки с датой t не раньше first_day − months месяцев."""
    return np.asarray(dates, dtype="datetime64[ns]") >= np.datetime64(pd.Timestamp(first_day) - pd.DateOffset(months=months))


def _x(df: pd.DataFrame) -> np.ndarray:
    return df[list(REGS)].to_numpy(dtype=float)


def usable(df: pd.DataFrame) -> np.ndarray:
    """Строки, где все шесть регрессоров конечны и ≥ 0."""
    x = _x(df)
    return np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)


def design(df: pd.DataFrame) -> np.ndarray:
    """[1, d0^λ, w0^λ, m0^λ, J_t^λ, J_{t−1}^λ, J_{t−5}^λ]; на непригодных строках — нули (их отбрасывает вызывающий)."""
    x, ok = _x(df), usable(df)
    return np.column_stack([np.ones(len(df)), np.where(ok[:, None], x, 0.0) ** LAM])


def fit(df: pd.DataFrame, rv: np.ndarray, mask: np.ndarray) -> dict | None:
    """МНК по пригодным строкам маски с конечной неотрицательной целью. dict(coef, lo, hi, mean — min, max, среднее цели RV^λ, n, rank) или None, если строк меньше MIN_ROWS."""
    d, r = df[mask], np.asarray(rv, dtype=float)[mask]
    ok = usable(d) & np.isfinite(r) & (r >= 0)
    if int(ok.sum()) < MIN_ROWS:
        return None
    z = r[ok] ** LAM
    coef, _, rank, _ = np.linalg.lstsq(design(d)[ok], z, rcond=None)
    return {"coef": coef, "lo": float(z.min()), "hi": float(z.max()), "mean": float(z.mean()), "n": int(ok.sum()), "rank": int(rank)}


def raw_forecast(df: pd.DataFrame, f: dict) -> np.ndarray:
    """Прогноз в шкале RV^λ до фильтра (на непригодных строках — NaN)."""
    out = np.full(len(df), np.nan)
    ok = usable(df)
    out[ok] = design(df)[ok] @ f["coef"]
    return out


def replaced(df: pd.DataFrame, f: dict | None) -> np.ndarray:
    """Строки, где фильтр заменил прогноз средним цели (вне [min, max] или не конечный)."""
    if f is None:
        return np.zeros(len(df), dtype=bool)
    z = raw_forecast(df, f)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(z) | (z < f["lo"]) | (z > f["hi"])


def predict(df: pd.DataFrame, f: dict | None, fallback: float) -> np.ndarray:
    """Опора строк df: ln F, F = ẑ^(1/λ) после фильтра; без регрессии — fallback; результат конечен."""
    if f is None:
        return np.full(len(df), float(fallback))
    z = np.where(replaced(df, f), f["mean"], raw_forecast(df, f))
    return np.log(np.maximum(np.maximum(z, 0.0) ** (1.0 / LAM), EPS))
