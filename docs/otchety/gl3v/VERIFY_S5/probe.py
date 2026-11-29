"""Разведка входов: столбцы и размеры. Данные не старше 2026-02-27."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[4]
G = R / "data/regen/gl3v"
for p in ["T1/T1s5.Z.K1E1.KL0.dev.h1.parquet", "T1/T1s5.Z.K1E1.KL0.full.h1.parquet",
          "KAL/KAL.HARJ.KL1.dev.h1.parquet", "KAL/KAL.HARJ.KL1.full.h1.parquet"]:
    d = pd.read_parquet(G / p)
    print(p, d.shape, list(d.columns), d["date"].min(), d["date"].max())
    print(d.head(2).to_string())
f = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv", "jump"],
                    filters=[("date", "<=", pd.Timestamp("2026-02-27"))])
print(f.shape, f["date"].min(), f["date"].max(), f["ticker"].nunique())
print("rv<=0", (f["rv"] <= 0).sum(), "rv nan", f["rv"].isna().sum(), "jump nan", f["jump"].isna().sum(), "jump<=0", (f["jump"] <= 0).sum())
print(f.groupby("ticker")["date"].agg(["min", "max", "size"]).to_string())
print("dups", f.duplicated(["date", "ticker"]).sum(), "sorted", f.sort_values(["ticker", "date"]).index.equals(f.index))
