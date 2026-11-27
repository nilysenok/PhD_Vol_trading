"""T1, цикл 5: сжатие наклона прогноза по закрытым парам (карточка C5_CARD). ln F′ = a + b·ln f + v/2, оценка МНК ln y на ln f по парам с t⁺ ≤ d.
Кадр: date, ticker, rv (факт y), f (прогноз RV), tp (t⁺ цели). Суммы закрытых пар — `kal.pit._closed` (импорт, не правка). Только numpy/pandas; пишет только вызывающий."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1c5 import c5_spec as S


def _x(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    x, z = np.log(f), np.log(y)
    return np.column_stack([x, z, x * x, x * z, z * z])


def sums(fr: pd.DataFrame, group: str) -> tuple:
    """(сетка дат, ключи групп, n[G, D], S[G, D, 5]): число и суммы (x, z, xx, xz, zz) закрытых пар группы на каждую дату сетки."""
    grid = np.unique(pit._dates(fr["date"]))
    keys = sorted(fr["ticker"].unique()) if group == "ticker" else ["all"]
    ns, ss = [], []
    for k in keys:
        sub = fr[fr["ticker"] == k] if group == "ticker" else fr
        n, s = pit._closed([sub], _x, grid)
        ns.append(n)
        ss.append(s)
    return grid, keys, np.array(ns, float), np.array(ss)


def paths(fr: pd.DataFrame, kind: str) -> tuple:
    """(grid, keys, A[G, D], B[G, D], V[G, D]): параметры вида `kind` по датам сетки; тождественные (0, 1, 0) при малом пуле."""
    group, slope = S.KINDS[kind]
    grid, keys, n, s = sums(fr, group)
    nn = np.maximum(n, 1.0)
    sx, sz, sxx, sxz, szz = (s[..., i] for i in range(5))
    if slope:
        cxx, cxz = (sxx - sx ** 2 / nn).sum(0), (sxz - sx * sz / nn).sum(0)
        b = np.clip(np.divide(cxz, cxx, out=np.ones_like(cxx), where=cxx > 0), S.B_LO, S.B_HI)
    else:
        b = np.ones(n.shape[1])
    a = (sz - b * sx) / nn
    sse = (szz - 2 * b * sxz + b ** 2 * sxx - (sz - b * sx) ** 2 / nn).sum(0)
    v = np.maximum(sse / np.maximum(n.sum(0) - len(keys) - (1 if slope else 0), 1.0), 0.0)
    ok = (n >= S.MIN_G) & (n.sum(0) >= S.MIN_POOL)
    return grid, keys, np.where(ok, a, 0.0), np.where(ok, b, 1.0), np.where(ok, v, 0.0)


def lags_of(n_dates: int, sfx: str) -> np.ndarray:
    """Лаги реализаций контроля-сдвига: из [MARGIN; n − MARGIN], без повторов, seed из карточки."""
    return np.random.default_rng(S.SEEDS[sfx]).choice(np.arange(S.MARGIN, n_dates - S.MARGIN + 1), S.K_DRAWS, replace=False)


def apply(fr: pd.DataFrame, kind: str, lag: int = 0) -> pd.DataFrame:
    """Копия кадра с lnf = a + b·ln f и F = exp(v/2). lag > 0 — путь параметров прочитан с датой на `lag` сессий раньше (циклически)."""
    grid, keys, A, B, V = paths(fr, kind)
    di = (np.searchsorted(grid, pit._dates(fr["date"])) - lag) % len(grid)
    gi = np.searchsorted(keys, fr["ticker"].to_numpy()) if len(keys) > 1 else np.zeros(len(fr), int)
    x = np.log(fr["f"].to_numpy(float))
    out = fr.copy()
    out["lnf"] = A[gi, di] + B[gi, di] * x
    out["F"] = np.exp(V[gi, di] / 2)
    return out
