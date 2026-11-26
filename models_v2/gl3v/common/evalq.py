"""Оценка прогнозов шкалой О: QLIKE, D1, D2, по годам и бумагам, 2026 отдельно; строгое выравнивание рядов.

Формат прогноза: DataFrame со столбцами date, ticker, rv (факт цели), f (прогноз RV). Сохранённые файлы
диссертации (rv_actual, rv_pred) приводит к нему `from_saved`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

YEARS_D1 = tuple(range(2017, 2026))  # годы D1/D2 основной шкалы


class KeyMismatch(Exception):
    """Сравниваемые ряды не совпадают по строкам (ключам, фактам) или содержат неверные прогнозы."""


def from_saved(df: pd.DataFrame) -> pd.DataFrame:
    """Сохранённый прогноз (date, ticker, rv_actual, rv_pred) -> (date, ticker, rv, f)."""
    out = df.rename(columns={"rv_actual": "rv", "rv_pred": "f"})
    return out[["date", "ticker", "rv", "f"]].copy()


def qlike(rv, f):
    """QLIKE = r − ln r − 1, r = rv/f (формула протокола, разд. 2). Требует rv > 0 и f > 0."""
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


def align(frames: dict) -> pd.DataFrame:
    """Строгое выравнивание рядов -> широкая таблица потерь.

    Строки с rv <= 0 исключаются у всех рядов одинаково. Затем КАЖДЫЙ ряд обязан иметь тот же набор ключей
    (date, ticker) без дублей, тот же факт rv (rtol 1e-9) и конечный f > 0; иначе KeyMismatch (не пересечение!).
    Возвращает DataFrame: date, ticker, rv, year, и столбец QLIKE на каждое имя ряда.
    """
    if not frames:
        raise KeyMismatch("нет рядов")
    base = None
    losses = {}
    for name, df in frames.items():
        d = df[df["rv"] > 0].copy()
        d["date"] = pd.to_datetime(d["date"])
        if d.duplicated(["date", "ticker"]).any():
            raise KeyMismatch(f"{name}: дубли ключей")
        if not (np.isfinite(d["f"]).all() and (d["f"] > 0).all()):
            raise KeyMismatch(f"{name}: прогноз не конечен или <= 0")
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        if base is None:
            base = d[["date", "ticker", "rv"]].copy()
            first = name
        else:
            if len(d) != len(base) or not (d["date"].values == base["date"].values).all() \
                    or not (d["ticker"].values == base["ticker"].values).all():
                raise KeyMismatch(f"{name}: ключи не совпадают с {first}")
            if not np.allclose(d["rv"].values, base["rv"].values, rtol=1e-9, atol=0):
                raise KeyMismatch(f"{name}: факт rv не совпадает с {first}")
        losses[name] = qlike(d["rv"].values, d["f"].values)
    out = base.copy()
    out["year"] = out["date"].dt.year
    for name, v in losses.items():
        out[name] = v
    return out


def by_year(L: pd.DataFrame, names: list) -> pd.DataFrame:
    """Средний QLIKE по календарным годам (пул строк года): индекс — год, столбцы — ряды."""
    return L.groupby("year")[list(names)].mean()


def d1(L: pd.DataFrame, names: list, years=YEARS_D1) -> pd.Series:
    """D1 — простое среднее годовых QLIKE по годам `years`, присутствующим в L (внутри года — пул строк)."""
    by = by_year(L, names)
    return by.loc[[y for y in years if y in by.index]].mean()


def d2(L: pd.DataFrame, names: list, years=YEARS_D1) -> pd.Series:
    """D2 — пул строк по годам `years` (каждая строка с равным весом)."""
    return L[L["year"].isin(list(years))][list(names)].mean()


def y2026(L: pd.DataFrame, names: list) -> pd.Series:
    """Средний QLIKE строк 2026 года (отдельная строка отчёта); NaN, если строк нет."""
    sub = L[L["year"] == 2026]
    return sub[list(names)].mean() if len(sub) else pd.Series(np.nan, index=list(names))


def by_ticker(L: pd.DataFrame, names: list, years=YEARS_D1) -> pd.DataFrame:
    """Средний QLIKE по бумагам (пул строк по годам `years`)."""
    return L[L["year"].isin(list(years))].groupby("ticker")[list(names)].mean()


def table(L: pd.DataFrame, names: list) -> pd.DataFrame:
    """Сводка: строки — ряды; столбцы D1, D2, Y2026, n (число строк years D1/D2)."""
    n = int(L["year"].isin(YEARS_D1).sum())
    return pd.DataFrame({"D1": d1(L, names), "D2": d2(L, names), "Y2026": y2026(L, names), "n": n})


def rel_adv(q_a: float, q_b: float) -> float:
    """Относительное преимущество A над B в процентах: (1 − Q_A/Q_B)·100 (протокол, разд. 4)."""
    return (1.0 - q_a / q_b) * 100.0
