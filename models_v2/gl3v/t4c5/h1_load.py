"""Р5-C5H1: кадр h1 из `T4C4H1.unit_h1_O.pkl` (ряд B0 = L цикла 4, ln F) — только dev (t⁺ ≤ 2021-12-31); QLIKE не считается.

Столбцы: date, ticker, tp, y, lf. Только чтение; ничего ≥ 2022 в файле нет, это проверяется.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PKL = ROOT / "data/regen/gl3v/T4/T4C4H1.unit_h1_O.pkl"
DEV_END = pd.Timestamp("2021-12-31")


def load_h1(path: Path = PKL, series: str = "B0") -> pd.DataFrame:
    with open(path, "rb") as f:
        r = pickle.load(f)
    key, s = r["key"], np.asarray(r["series"][series], float)
    if len(key) != len(s):
        raise ValueError(f"ключ {len(key)} строк, ряд {len(s)}")
    fr = key.assign(lf=s)[["date", "ticker", "tp", "y", "lf"]]
    if fr["tp"].max() > DEV_END:
        raise RuntimeError(f"t⁺ {fr['tp'].max()} за границей dev")
    return fr.sort_values(["date", "ticker"]).reset_index(drop=True)
