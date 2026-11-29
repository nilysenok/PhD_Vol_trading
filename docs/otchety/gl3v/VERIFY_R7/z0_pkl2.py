"""Р5-VER7: разведка rfit / key / grid ряда C7 ANC h5 (только чтение)."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
R = Path(__file__).resolve().parents[4]
T = R / "data/regen/gl3v/T4"
u = pickle.load(open(T / "T4C7H5.full_h5_O.pkl", "rb"))
print(u["rfit"].head(25).to_string())
print(u["rfit"].dtypes)
print(u["key"].head(), u["key"].dtypes, u["key"].date.min(), u["key"].date.max(), u["key"].tp.max())
for g in u["grid"]:
    print(g)
for k, v in u["series"].items():
    print(k, np.nanmin(v), np.nanmax(v), v[:3])
d = pd.read_parquet(T / "T4C7H5.ANC.full_h5.parquet")
print(d.head(), d.shape)
for n in ("T4C7H5.unit_h5_O.pkl",):
    w = pickle.load(open(T / n, "rb"))
    print(n, {k: (type(v).__name__, getattr(v, "shape", None)) for k, v in w.items()})
