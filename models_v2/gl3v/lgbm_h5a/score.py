"""М17 по кадрам зёрен: QLIKE шкалы О (`common.evalq`), потеря строки — среднее по зёрнам, QLIKE бумаги — среднее по её строкам, М17 — среднее по 17 бумагам (`common.m17`).

Строки с RV ≤ 0 исключаются одинаково у всех рядов (`evalq.align`). Окно: `lo ≤ дата ≤ hi` (full — 2017–2025, dev и тест 2019 — без обрезки).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17


def table(frames: list, col: str, lo: pd.Timestamp | None = None, hi: pd.Timestamp | None = None) -> pd.DataFrame:
    """date, ticker, rv, year, a — потеря строки (среднее QLIKE по зёрнам) для прогноза в столбце `col`."""
    ser = {}
    for i, f in enumerate(frames):
        m = np.ones(len(f), bool) if lo is None else ((f["date"] >= lo) & (f["date"] <= hi)).to_numpy()
        ser[f"s{i}"] = f.loc[m, ["date", "ticker", "rv"]].assign(f=f.loc[m, col].to_numpy(float))
    L = evalq.align(ser)
    L["a"] = L[list(ser)].mean(axis=1)
    return L[["date", "ticker", "rv", "year", "a"]]


def m17_of(L: pd.DataFrame, years=None) -> float:
    ys = sorted(set(L["year"])) if years is None else list(years)
    return float(m17.m17(m17.per_ticker(L, ["a"], ys))["a"])


def m17_frames(frames: list, col: str, lo=None, hi=None, years=None) -> float:
    return m17_of(table(frames, col, lo, hi), years)
