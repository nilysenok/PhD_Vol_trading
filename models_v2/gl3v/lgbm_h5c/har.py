"""Линейная HAR своей бумаги для цели h5 (опора init_score; карточка H5-23, PORYADOK разд. 4, RAZVEDKA разд. 3).

ln(RV_{t+5} + 1e-10) = b0 + b1·l1 + b2·l5 + b3·l22, l1 = ln rv_pit_d, l5 / l22 — ln среднего rv_pit за 5 / 22 сессии бумаги по d включительно (`lgbm_h5b.market.level_frame`).
МНК по бумаге на обучающих строках шага (без задетых пар IRAO); строки без полного окна l22 в МНК не входят, их опора — среднее цели в МНК-выборке бумаги (правило до счёта).
Контроль «чужая бумага»: коэффициенты и среднее соседа по алфавиту на входах своей бумаги.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import market
from models_v2.gl3v.lgbm_h5c import inputs, spec


def design(pr: pd.DataFrame, P: pd.DataFrame) -> np.ndarray:
    """Матрица (len(pr), 3): l1, l5, l22 дня d строки пары (по ключу date, ticker); пустое — NaN."""
    L = market.level_frame(P)[0]
    m = pr[["date", "ticker"]].merge(L, on=["date", "ticker"], how="left", validate="many_to_one")
    if len(m) != len(pr):
        raise ValueError("слияние входов HAR изменило число строк")
    return m[["l1", "l5", "l22"]].to_numpy(float)


def fit_ticker(Z: np.ndarray, y: np.ndarray, rows: np.ndarray) -> tuple:
    """(коэффициенты b0…b3, среднее цели) по строкам `rows` с полным окном; мало строк — отказ."""
    r = rows[np.isfinite(Z[rows]).all(axis=1)]
    if len(r) < spec.HAR_MIN_ROWS:
        raise SystemExit(f"отказ: HAR — {len(r)} строк МНК (нужно ≥ {spec.HAR_MIN_ROWS})")
    A = np.column_stack([np.ones(len(r)), Z[r]])
    beta = np.linalg.lstsq(A, y[r], rcond=None)[0]
    return beta, float(y[r].mean())


def fits(pr: pd.DataFrame, Z: np.ndarray, y: np.ndarray, fit: np.ndarray) -> dict:
    """{бумага: (b, среднее)} по обучающим строкам шага `fit` (индексы строк pr, маска IRAO уже снята)."""
    tk = pr["ticker"].to_numpy()
    return {t: fit_ticker(Z, y, fit[tk[fit] == t]) for t in sorted(set(tk))}


def predict(pr: pd.DataFrame, Z: np.ndarray, coef: dict, foreign: bool = False) -> np.ndarray:
    """Опора ln-прогноза для всех строк pr: HAR своей бумаги (или соседа при foreign); без полного окна — среднее."""
    out = np.empty(len(pr))
    tk = pr["ticker"].to_numpy()
    for t in coef:
        ix = np.where(tk == t)[0]
        b, mean = coef[inputs.neighbor(t) if foreign else t]
        ok = np.isfinite(Z[ix]).all(axis=1)
        out[ix] = np.where(ok, b[0] + (np.nan_to_num(Z[ix]) * b[1:]).sum(axis=1), mean)  # без matmul: на этой машине он даёт ложные предупреждения BLAS
    return out


def init_score(pr: pd.DataFrame, Z: np.ndarray, y: np.ndarray, fit: np.ndarray, foreign: bool = False) -> np.ndarray:
    """Опора для всех строк pr по шагу с обучением `fit`: коэффициенты — только по строкам `fit`."""
    return predict(pr, Z, fits(pr, Z, y, fit), foreign)
