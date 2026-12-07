"""М17, QLIKE бумаги и М17 по годам из таблиц потерь (`data.table`). Определения — только импорт `common.m17`.

Чтение А — строка относится к году даты прогноза; чтение Б — дополнительно дата цели не позже конца окна (`spec.PERIODS`: 31.12.2025 для 2017–2025,
03.02.2026 для периодов с 2026 годом — там все цели не позже 03.02.2026, поэтому Б = А). Нет строк в окне — NaN (подмены нет).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17 as _m17
from . import spec


def rows(L: pd.DataFrame, years, reading: str, end: pd.Timestamp) -> pd.DataFrame:
    d = L[L["year"].isin(list(years))]
    return d[d["tp"] <= end] if reading == "B" else d


def per_ticker(L: pd.DataFrame, years, reading: str, end: pd.Timestamp) -> pd.Series:
    """QLIKE бумаги (среднее потерь её строк) по 17 бумагам; пусто — NaN у всех."""
    d = rows(L, years, reading, end)
    if d.empty:
        return pd.Series(np.nan, index=sorted(L["ticker"].unique()), name="a")
    return _m17.per_ticker(d, ["a"], sorted(set(d["year"])))["a"].reindex(sorted(L["ticker"].unique()))


def m17(L: pd.DataFrame, years, reading: str, end: pd.Timestamp) -> float:
    t = per_ticker(L, years, reading, end)
    if t.isna().all():
        return float("nan")
    return float(_m17.m17(t.to_frame("a"))["a"])


def n_rows(L: pd.DataFrame, years, reading: str, end: pd.Timestamp) -> int:
    return int(len(rows(L, years, reading, end)))


def by_year(L: pd.DataFrame, reading: str) -> dict:
    """год -> М17; 2017–2025 — Б с датой цели ≤ 31.12.2025, 2026 — не позже 03.02.2026 (там Б = А)."""
    out = {}
    for y in (*spec.Y_FULL, 2026):
        end = spec.LIMIT if y == 2026 else spec.B_FULL
        out[y] = m17(L, (y,), reading, end)
    return out


def period(L: pd.DataFrame, name: str, reading: str) -> float:
    years, end = spec.PERIODS[name]
    return m17(L, years, reading, end)


def t19(L: pd.DataFrame, reading: str = "A") -> float:
    """Тест 2019: строки 2019 года; чтения равны (цели 2019 года ≤ 2020-02), Б — цель ≤ 31.12.2025."""
    return m17(L, (2019,), reading, spec.B_FULL)
