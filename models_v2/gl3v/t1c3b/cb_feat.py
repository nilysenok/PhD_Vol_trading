"""T1 цикл 3B: регрессоры HAR-C и контроль «циклический сдвиг всего блока ln C внутри бумаги» (карточка C3B_CARD).
Сдвигаются только пригодные строки бумаги (ok), все три столбца блока вместе на один лаг, значения не покидают бумагу."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c3 import c3_feat
from models_v2.gl3v.t1c3b import cb_spec


def valid_counts(p: pd.DataFrame, ok: np.ndarray) -> dict:
    """{бумага: число пригодных строк n} — основа диапазона лагов [252; n − 252]."""
    return {t: int(ok[ix].sum()) for t, ix in p.groupby("ticker", sort=False).indices.items()}


def shift_block(X: np.ndarray, ok: np.ndarray, tickers: np.ndarray, lags: dict) -> np.ndarray:
    """Весь блок X (все столбцы) циклически сдвинут по пригодным строкам каждой бумаги на её лаг; непригодные строки не трогаются."""
    out = X.copy()
    for t, lag in lags.items():
        ix = np.where((tickers == t) & ok)[0]
        n = len(ix)
        out[ix] = X[ix][(np.arange(n) - lag) % n]
    return out


def build(p: pd.DataFrame, draw: int | None = None, lags: dict | None = None) -> tuple:
    """(X, ok). draw None — HAR-C (ln C_d, ln C_w, ln C_m); draw = j — тот же блок, сдвинутый на лаги j-й реализации (lags[t][j])."""
    C, ok, _ = c3_feat.harc_block(p)
    if draw is None:
        return C, ok
    lags = lags if lags is not None else cb_spec.draw_lags(valid_counts(p, ok))
    return shift_block(C, ok, p["ticker"].to_numpy(), {t: int(v[draw]) for t, v in lags.items()}), ok


def check_shift(X0: np.ndarray, X1: np.ndarray, ok: np.ndarray, tickers: np.ndarray) -> list:
    """Свойства честного сдвига блока: список нарушений (пусто — честно).
    (а) непригодные строки не тронуты; (б) в каждой бумаге мультимножество значений каждого столбца сохранено (значения не ушли в другую бумагу);
    (в) все столбцы сдвинуты одинаково: строка-источник одна для всех столбцов; (г) сдвиг не тождественный."""
    bad = []
    if not np.array_equal(X0[~ok], X1[~ok]):
        bad.append("тронуты непригодные строки")
    moved = False
    for t in np.unique(tickers):
        ix = np.where((tickers == t) & ok)[0]
        for c in range(X0.shape[1]):
            if not np.array_equal(np.sort(X0[ix, c]), np.sort(X1[ix, c])):
                bad.append(f"{t}: столбец {c} — набор значений изменён (выход за бумагу)")
        if not np.array_equal(X0[ix], X1[ix]):
            moved = True
        for c in range(1, X0.shape[1]):  # одинаковый сдвиг: для каждой строки источник совпадает по всем столбцам
            src0 = _source(X0[ix, 0], X1[ix, 0])
            srcc = _source(X0[ix, c], X1[ix, c])
            if src0 is not None and srcc is not None and src0 != srcc:
                bad.append(f"{t}: столбец {c} сдвинут иначе, чем столбец 0")
    if not moved:
        bad.append("сдвиг тождественный")
    return bad


def _source(a: np.ndarray, b: np.ndarray):
    """Лаг s, при котором b[i] = a[(i − s) mod n] для всех i (по минимальному s ≥ 0); None, если такого нет."""
    n = len(a)
    for s in range(n):
        if np.array_equal(b, a[(np.arange(n) - s) % n]):
            return s
    return None
