"""Цель обучения Т20ц (карточка, запись «блок X-021 … до счёта круга 7»): среднее RV дней t+1…t+h своей бумаги; средний остаток поправки. Чистые функции без чтения файлов.

RV дня t+k своей бумаги — столбец `y1` строки t+k−1 (строки одной бумаги идут по торговым дням подряд; `y_h` строки t = RV дня t+h = `y1` строки t+h−1: проверено на матрице, тест `st19_real`).
Средняя цель строки t = среднее `y1` строк t…t+h−1; нет хотя бы одного дня (пропуск, конец истории) — NaN: строка в обучение не входит. Согласованность дат: дата цели `tp1` строки t+h−1 равна
`tp_h` строки t, иначе ValueError (дыра в днях). Обучающая маска (`windows.split`) требует, чтобы дата t+h была раньше первого дня прогнозного периода — значит, все h дней среднего известны.
Поправка: ŷ* = ŷ + средний остаток (ln(RV_{t+h} + EPS) − ŷ) по строкам обучающей части с RV_{t+h} > 0 (как исключает строки `cell._var`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .consts import EPS


def forward_mean(day_rv: np.ndarray, h: int) -> np.ndarray:
    """Строка t = среднее day_rv[t:t+h] (day_rv[i] = RV дня i+1); окно не уложилось или в нём пропуск — NaN."""
    a = np.asarray(day_rv, dtype=float)
    out = np.full(len(a), np.nan)
    if len(a) >= h:
        out[: len(a) - h + 1] = sliding_window_view(a, h).mean(axis=1)
    return out


def mean_target(panel: pd.DataFrame, ticker: str, h: int) -> pd.Series:
    """Средняя цель по датам t бумаги: {дата t: среднее RV дней t+1…t+h} (NaN — нет всех h дней). Ряд — по ВСЕЙ панели бумаги, до любых обрезок."""
    g = panel[panel["ticker"] == ticker].sort_values("date", kind="stable")
    mt = forward_mean(g["y1"].to_numpy(dtype=float), h)
    tp1, tph = g["tp1"].to_numpy(), g[f"tp{h}"].to_numpy()
    n = len(g)
    if n >= h:
        last = tp1[h - 1:]  # tp1 строки t+h−1 для t = 0…n−h
        both = ~(pd.isna(last) | pd.isna(tph[: n - h + 1]))
        if (last[both] != tph[: n - h + 1][both]).any():
            raise ValueError(f"{ticker} h{h}: дата цели tp1 строки t+h−1 не равна tp{h} строки t (дыра в днях бумаги)")
    return pd.Series(mt, index=g["date"].to_numpy())


def log_target(df: pd.DataFrame, panel: pd.DataFrame, ticker: str, h: int) -> np.ndarray:
    """ln(среднее RV дней t+1…t+h + EPS) для строк df (NaN, если среднее не определено)."""
    m = df["date"].map(mean_target(panel, ticker, h)).to_numpy(dtype=float)
    return np.where(np.isfinite(m), np.log(np.where(np.isfinite(m), m, 1.0) + EPS), np.nan)


def mean_residual(rv: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> float:
    """Средний остаток ln(RV_{t+h} + EPS) − ŷ по строкам с RV_{t+h} > 0 (цель — RV одного дня t+h, не среднее; массивы — строки обучающей части). Таких строк нет — 0,0."""
    ok = np.asarray(rv, dtype=float) > 0
    return float(np.mean((np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float))[ok])) if ok.any() else 0.0
