"""Р4-V п.1: вторая сверка — авторский common.m17 на моей таблице потерь."""
import sys
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
sys.path.insert(0, R)
from models_v2.gl3v.common import m17 as M
d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet")
S = ["F", "B0", "H", "X", "L", "D1r", "C1k"]
for s in S:
    d["q_" + s] = d.rv / d["f_" + s] - np.log(d.rv / d["f_" + s]) - 1
d["year"] = d.date.dt.year
names = ["q_" + s for s in S]
a = M.m17(M.per_ticker(d, names, range(2017, 2026)))
mine = d.groupby("ticker")[names].mean().mean()
print("common.m17 vs мой, max|diff|:", float(np.max(np.abs(a.to_numpy() - mine.to_numpy()))))
print(a.round(5).to_dict())
