"""Независимый пересчёт М17 шкалы О из ряда parquet (Р5-TESTYR7, класс № 224 (г)): своя формула, модули `common.m17` / `stat.*` не вызываются.

QLIKE = r − ln r − 1, r = rv / f; строки с rv ≤ 0 исключаются; М17 = среднее по бумагам среднего дневных потерь бумаги.
Окна: full — годы даты прогноза 2017–2025; dev — годы 2017–2021 и t⁺ ≤ 31.12.2021 (столбец `tp`, если он есть).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17_of(d: pd.DataFrame, col: str = "f", window: str = "full") -> float:
    d = d[d["rv"] > 0].copy()
    d["date"] = pd.to_datetime(d["date"])
    y = d["date"].dt.year
    keep = y.between(2017, 2025) if window == "full" else y.between(2017, 2021) & (pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31"))
    d = d[keep]
    d["q"] = qlike(d["rv"], d[col])
    per = d.groupby("ticker")["q"].mean()
    assert len(per) == 17, len(per)
    return float(per.mean())
