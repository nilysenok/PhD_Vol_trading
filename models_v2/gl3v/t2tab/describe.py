"""Таблица 2.7: описательная статистика дневной RV по 17 бумагам и итогом, период 2017–2025.

Данные ≥ 2026-01-01 не читаются: фильтр стоит в самом чтении parquet (pyarrow filters), а не после."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

START, END = dt.date(2017, 1, 1), dt.date(2025, 12, 31)
COLS = ["n", "mean", "std", "min", "p25", "median", "p75", "max", "skew", "kurt_excess", "ln_mean", "ln_std"]


def load_rv(path: Path, tickers=None) -> pd.DataFrame:
    """(date, ticker, rv) за [START, END]; фильтр по дате — при чтении файла."""
    flt = [("date", ">=", START), ("date", "<=", END)]
    d = pd.read_parquet(path, columns=["date", "ticker", "rv"], filters=flt)
    if len(d) and max(d["date"]) > END:
        raise ValueError("данные позже 2025-12-31 попали в статистику")
    return d if tickers is None else d[d["ticker"].isin(tickers)]


def describe(x: pd.Series) -> dict:
    """Показатели ряда RV: n, среднее, СКО (ddof=1), квантили, асимметрия и эксцесс (избыточный, несмещённые оценки pandas), ln RV по RV>0."""
    x = x.dropna()
    lx = np.log(x[x > 0])
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x.min()),
            "p25": float(x.quantile(0.25)), "median": float(x.median()), "p75": float(x.quantile(0.75)),
            "max": float(x.max()), "skew": float(x.skew()), "kurt_excess": float(x.kurt()),
            "ln_mean": float(lx.mean()), "ln_std": float(lx.std(ddof=1))}


def table(d: pd.DataFrame, tickers) -> list:
    """Строки: по бумаге в порядке `tickers`, затем «ИТОГО» (все наблюдения бумага-день вместе) и первая/последняя дата."""
    rows = []
    for t in list(tickers) + [None]:
        s = d if t is None else d[d["ticker"] == t]
        r = describe(s["rv"])
        r["first"], r["last"] = str(min(s["date"])), str(max(s["date"]))
        rows.append({"ticker": "ИТОГО" if t is None else t, **r})
    return rows
