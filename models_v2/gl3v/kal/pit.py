"""Множители калибровки уровня КЛ1–КЛ6 по закрытым парам (протокол KAL/PROTOKOL_KAL.md, толкование (24)).

Закрытая пара для прогноза с датой d — пара (дата, бумага) с t⁺ ≤ d. Модуль самодостаточен (только numpy/pandas): его копии используются как мутанты.
Кадр: столбцы date, ticker, rv (факт y), f (прогноз F), tp (t⁺ цели).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PAIRS = 60  # меньше закрытых пар в группе — c = 1
HALF_LIFE = 126  # полураспад КЛ6 в сессиях (объявлен до счёта)
VARIANTS = ("KL1", "KL2", "KL3", "KL4", "KL5", "KL6", "KL6b")


def _good(df: pd.DataFrame) -> np.ndarray:
    """Строки, пригодные для оценки: y > 0, F > 0, оба конечны."""
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    return (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)


def _dates(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy("datetime64[ns]")


def _closed(pools: list, xfun, d_query: np.ndarray):
    """Для каждой даты запроса: число закрытых пар (t⁺ ≤ d) и суммы столбцов xfun(y, F) по ним; пул — объединение кадров `pools`."""
    tp, xs = [], []
    for p in pools:
        g = _good(p)
        tp.append(_dates(p["tp"])[g])
        xs.append(xfun(p["rv"].to_numpy(float)[g], p["f"].to_numpy(float)[g]))
    tp, x = np.concatenate(tp), np.vstack(xs)
    o = np.argsort(tp, kind="stable")
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x[o], axis=0)])
    n = np.searchsorted(tp[o], d_query, side="right")
    return n, cs[n]


def _x1(y, f):
    e = np.log(y / f)
    return np.column_stack([e, e * e])


def _x2(y, f):
    return np.exp(np.log(y / f))[:, None]


def _x3(y, f):
    return (y / f)[:, None]


def _from_sums(variant: str, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Множитель из числа закрытых пар n и сумм s; n < MIN_PAIRS → 1."""
    nn = np.maximum(n, 2).astype(float)
    if variant == "KL1":
        var = np.maximum((s[:, 1] - s[:, 0] ** 2 / nn) / (nn - 1.0), 0.0)
        c = np.exp(var / 2.0)
    else:
        c = s[:, 0] / nn
    return np.where(n >= MIN_PAIRS, c, 1.0)


def _ewma(df: pd.DataFrame, ratio: bool = False) -> np.ndarray:
    """КЛ6: exp(EWMA e) по закрытым парам, вес 0,5^((k(d) − k(t⁺))/HALF_LIFE), k — номер сессии (различная дата ряда или цели).
    КЛ6b (`ratio=True`, толкование (31)): EWMA самого отношения y/F с теми же весами, без экспоненты (среднее отношения — оптимум QLIKE)."""
    d, tp, g = _dates(df["date"]), _dates(df["tp"]), _good(df)
    grid = np.unique(np.concatenate([d, tp]))
    kt = np.searchsorted(grid, tp[g])
    e = df["rv"].to_numpy(float)[g] / df["f"].to_numpy(float)[g]
    e = e if ratio else np.log(e)
    a_e = np.bincount(kt, weights=e, minlength=len(grid))
    a_n = np.bincount(kt, minlength=len(grid)).astype(float)
    lam = 0.5 ** (1.0 / HALF_LIFE)
    m, s, w, cnt = np.ones(len(grid)), 0.0, 0.0, 0.0
    for k in range(len(grid)):
        s, w, cnt = lam * s + a_e[k], lam * w + a_n[k], cnt + a_n[k]
        m[k] = (s / w if ratio else np.exp(s / w)) if cnt >= MIN_PAIRS else 1.0
    return m[np.searchsorted(grid, d)]


def factor(df: pd.DataFrame, variant: str, pools: list | None = None) -> np.ndarray:
    """Множитель c для каждой строки `df` (в порядке строк). `pools` — кадры пула оценки (КЛ5: три горизонта одного зерна); по умолчанию сам `df`."""
    if variant not in VARIANTS:
        raise ValueError(f"неизвестный вариант {variant!r}")
    if variant in ("KL6", "KL6b"):
        return _ewma(df, ratio=variant == "KL6b")
    xf = {"KL1": _x1, "KL2": _x2}.get(variant, _x3)
    if variant == "KL4":
        c = np.ones(len(df))
        for _, ix in df.groupby("ticker").indices.items():
            n, s = _closed([df.iloc[ix]], xf, _dates(df["date"])[ix])
            c[ix] = _from_sums("KL3", n, s)
        return c
    n, s = _closed(pools or [df], xf, _dates(df["date"]))
    return _from_sums(variant, n, s)
