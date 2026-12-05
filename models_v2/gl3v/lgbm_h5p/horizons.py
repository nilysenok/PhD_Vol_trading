"""H5-65: строки обучения «d × горизонт k» с закрытием по дате цели t+k (PIT) и матрицы обучения / прогноза. Чистые функции над таблицами, файлов не читают.

Для строки d базы GF175 цель горизонта k — ln(RV_{t+k} + EPS) по сессиям СВОЕЙ бумаги (`lgbm_h5l.target.window_columns(P, k, k)`), дата цели tpk = дата сессии t+k.
В обучение якоря с границей edge идут только пары (d, k) с конечной целью и tpk ≤ edge (`lgbm_h5l.target.window_rows`); `problems` — утверждения, которыми обучение проверяет себя:
ни одной пары с tpk после edge, ни одной цели в годах теста. Мутанты «закрытие по t+5», «без закрытия», «цель тестового года» ловятся тестами.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5l import target as LT


class Stack(NamedTuple):
    idx: np.ndarray  # строки пар pr
    k: np.ndarray  # горизонт строки
    y: np.ndarray  # ln(RV_{t+k} + EPS)
    tp: np.ndarray  # дата цели t+k (datetime64[ns])
    dropped: int  # сколько (d, k) снято закрытием


def stack(fit: np.ndarray, hz: dict, horizons: tuple, edge: pd.Timestamp) -> Stack:
    """Пары (d, k), d ∈ fit, k ∈ horizons, с закрытой целью (tpk ≤ edge); порядок — по k, внутри k — порядок fit."""
    idx, kk, yy, tt, dropped = [], [], [], [], 0
    for k in horizons:
        yk, tpk = hz[k]
        rows, dr = LT.window_rows(fit, yk, tpk, edge)
        idx.append(rows)
        kk.append(np.full(len(rows), k, dtype=int))
        yy.append(yk[rows])
        tt.append(tpk[rows])
        dropped += dr
    return Stack(np.concatenate(idx), np.concatenate(kk), np.concatenate(yy), np.concatenate(tt), dropped)


def problems(st: Stack, edge: pd.Timestamp, test_start: pd.Timestamp) -> list:
    """Утверждения обучения: нет пар с целью после границы обучения, нет целей тестового года, нет пустых целей и дат."""
    bad = []
    nat = np.isnat(st.tp)
    late = (st.tp > np.datetime64(edge)) & ~nat
    test = (st.tp >= np.datetime64(test_start)) & ~nat
    if late.any():
        bad.append(f"{int(late.sum())} обучающих пар с датой цели t+k после {edge.date()}")
    if test.any():
        bad.append(f"{int(test.sum())} обучающих пар с целью в годах теста (с {test_start.date()})")
    if nat.any() or not np.isfinite(st.y).all():
        bad.append("обучающие пары с пустой целью или датой цели")
    return bad


def train_matrix(X15: np.ndarray, st: Stack, kcol: bool) -> np.ndarray:
    """15 входов GF175 строк стека; при kcol — 16-й столбец k (число)."""
    X = X15[st.idx]
    return np.column_stack([X, st.k.astype(float)]) if kcol else X


def predict_matrix(X15: np.ndarray, te: np.ndarray, kcol: bool, k: int) -> np.ndarray:
    """Матрица прогноза тестовых строк te: входы GF175 и (при kcol) k = горизонт прогноза (5)."""
    X = X15[te]
    return np.column_stack([X, np.full(len(te), float(k))]) if kcol else X
