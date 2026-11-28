"""Разведка схем рядов (только чтение): форма, столбцы, диапазон дат."""
import sys
import pandas as pd

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
for p in sys.argv[1:]:
    d = pd.read_parquet(R + p)
    print(p, d.shape, list(d.columns), str(d["date"].min())[:10], str(d["date"].max())[:10], d["ticker"].nunique())
