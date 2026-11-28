"""Полные колонки M7 LSTM h1 и ряда гибрида 2019."""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[5]
G = R / "data/regen/gl3v"
d = pd.read_parquet(G / "M7/M7-LSTM-full_h1.parquet")
print(list(d.columns))
print(d.head(2).T)
h = pd.read_parquet(G / "T2019/T2019.HYB.d1_h1.parquet")
print(list(h.columns), len(h), h.date.min(), h.date.max())
print(h.head(3))
