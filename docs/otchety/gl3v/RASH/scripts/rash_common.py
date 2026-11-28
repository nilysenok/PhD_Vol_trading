"""Р5-RAS: общие функции скриптов расследования расхождений (только чтение; читаются даты <= 2025-12-31, t+ — столбец tp ключей FIX).

М17 = равновзвешенное среднее по 17 бумагам среднего дневного QLIKE бумаги (определение `models_v2/gl3v/common/m17.py`);
D1 = среднее годовых pooled QLIKE (`common/evalq.py`); QLIKE = r - ln r - 1, r = rv / f.
Запуск скриптов — из корня репозитория: python3 -W ignore docs/otchety/gl3v/RASH/scripts/<имя>.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
R = ROOT / "data/regen/gl3v"
OUT = ROOT / "docs/otchety/gl3v/RASH"
LAST = pd.Timestamp("2025-12-31")  # последняя читаемая дата прогноза
DEV_END = 2021  # dev: t+ <= 2021-12-31 (толкование (60)/FIX)
KEYS_FIX = R / "T4/T4C4K.full_h1.parquet"  # 39 488 ключей FIX h1 со столбцом tp (t+)


def qlike(rv, f):
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


def read(path: Path, cols=None) -> pd.DataFrame:
    """Файл ряда; строки позже 2025-12-31 не материализуются (фильтр parquet)."""
    d = pd.read_parquet(path, columns=cols, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    return d


def frame(path: Path, rv=("rv", "y", "rv_actual"), f=("f_s0", "f", "F", "rv_pred")) -> pd.DataFrame:
    d = read(path)
    a = next(c for c in rv if c in d.columns)
    b = next(c for c in f if c in d.columns)
    return d.rename(columns={a: "rv", b: "f"})[["date", "ticker", "rv", "f"]]


def keys_fix() -> pd.DataFrame:
    """Ключи FIX (date, ticker, tp)."""
    k = read(KEYS_FIX, ["date", "ticker", "tp"])
    k["tp"] = pd.to_datetime(k["tp"])
    return k


def m17(d: pd.DataFrame, col="f") -> float:
    """М17 на строках кадра d (бумаг должно быть ровно 17)."""
    t = d.assign(q=qlike(d["rv"], d[col])).groupby("ticker")["q"].mean()
    assert len(t) == 17, f"бумаг {len(t)}"
    return float(t.mean())


def d1(d: pd.DataFrame, col="f") -> float:
    """D1: среднее по годам даты прогноза pooled QLIKE (исходная агрегация диссертации)."""
    q = d.assign(q=qlike(d["rv"], d[col]), y=d["date"].dt.year)
    return float(q.groupby("y")["q"].mean().mean())


def dev_mask(d: pd.DataFrame, keys: pd.DataFrame) -> pd.Series:
    """Маска dev по ключам FIX: t+ <= 2021-12-31."""
    t = d[["date", "ticker"]].merge(keys, on=["date", "ticker"], how="left")["tp"]
    return (t.dt.year <= DEV_END).to_numpy()


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    df.to_csv(p, index=False)
    print(f"записано {p.relative_to(ROOT)} ({len(df)} строк)")
    return p
