"""T3, цикл C12: калибровка уровня КЛБ / КЛБ4 — множитель по закрытым парам в скользящем окне, с рамками и ограничением скорости (классы № 120, 122 в новом коде).

Закрытая пара для даты d — пара (дата, бумага) с t⁺ ≤ d (как `kal.pit`). Сетка сессий — объединение дат и t⁺ кадра (`kal.pit._ewma`).
Оценка на сессии k: среднее отношения y/F по парам, закрытым в последние W сессий (окно k−W+1…k); < MIN пар — оценка 1. Целевой ln c = clip(ln оценки, ±B).
Рекурсия по сессиям: ln c_k = ln c_{k−1} + clip(целевой_k − ln c_{k−1}, ±STEP), ln c_{−1} = 0. Множитель строки с датой d — c на сессии d.
КЛБ — пул всех бумаг кадра, КЛБ4 — своя рекурсия по каждой бумаге (как КЛ4 против КЛ3). Константы объявлены в карточке и не подбираются. Модуль самодостаточен (numpy/pandas + `spec`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t3c12 import spec as S


def _good(df: pd.DataFrame) -> np.ndarray:
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    return (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)


def _dates(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy("datetime64[ns]")


def path(ktp: np.ndarray, ratio: np.ndarray, n: int, w: int = S.KLB_W, b: float = S.KLB_B, step: float = S.KLB_STEP, mn: int = S.KLB_MIN) -> np.ndarray:
    """ln c по сессиям 0…n−1: ktp — номер сессии закрытия каждой пары, ratio — y/F пары."""
    a_s, a_n = np.bincount(ktp, weights=ratio, minlength=n), np.bincount(ktp, minlength=n).astype(float)
    cs, cn = np.concatenate([[0.0], np.cumsum(a_s)]), np.concatenate([[0.0], np.cumsum(a_n)])
    k = np.arange(n)
    lo = np.maximum(k + 1 - w, 0)
    s_, n_ = cs[k + 1] - cs[lo], cn[k + 1] - cn[lo]
    m = np.where(n_ >= mn, s_ / np.maximum(n_, 1.0), 1.0)
    tgt = np.clip(np.log(np.maximum(m, 1e-300)), -b, b)
    out, prev = np.zeros(n), 0.0
    for i in range(n):
        prev += min(max(tgt[i] - prev, -step), step)
        out[i] = prev
    return out


def factor(df: pd.DataFrame, variant: str) -> np.ndarray:
    """Множитель c для каждой строки `df` (в порядке строк); столбцы date, ticker, rv, f, tp."""
    if variant not in S.NEW_CALS:
        raise ValueError(f"неизвестный вариант {variant!r}")
    d, tp, g = _dates(df["date"]), _dates(df["tp"]), _good(df)
    grid = np.unique(np.concatenate([d, tp]))
    ktp = np.searchsorted(grid, tp)
    ratio = np.where(g, df["rv"].to_numpy(float) / np.where(g, df["f"].to_numpy(float), 1.0), 0.0)
    kd = np.searchsorted(grid, d)
    if variant == "KLB":
        lc = path(ktp[g], ratio[g], len(grid))
        return np.exp(lc[kd])
    c = np.ones(len(df))
    for _, ix in df.groupby("ticker").indices.items():
        ix = np.asarray(ix)
        gi = g[ix]
        lc = path(ktp[ix][gi], ratio[ix][gi], len(grid))
        c[ix] = np.exp(lc[kd[ix]])
    return c


def calibrate(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Кадр с f·c; ряд, уже калиброванный, повторно не калибруется."""
    if df.attrs.get("kal"):
        raise ValueError(f"ряд уже калиброван ({df.attrs.get('kal')})")
    k = factor(df, variant)
    out = df.assign(f=df["f"].to_numpy(float) * k, c=k)
    out.attrs["kal"] = variant
    return out
