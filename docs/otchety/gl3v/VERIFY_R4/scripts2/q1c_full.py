"""Р4-V2 п.1: какие строки full h1 расходятся и почему (rv = 0 в окнах)."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q1_s1 import forecast, kl1, G, m17, raw

f0 = forecast(pd.Timestamp("2026-02-27"), range(2017, 2027), 1)
ref = pd.read_parquet(G + "T1/T1s.S1.KL1.full.h1.parquet"); ref["date"] = pd.to_datetime(ref["date"])
print("rv==0 в сырых:", raw[raw.rv <= 0].to_string())
print("rv==0 в моём f0 (цель):", int((f0.rv <= 0).sum()), " в хранимом:", int((ref.rv <= 0).sum()))
j = f0.merge(ref, on=["date", "ticker"], suffixes=("_m", "_r"), how="inner")
j["rel"] = (j.f_m * j.c / j.f_r - 1).abs()      # c хранимый — сравнить KL0 (мой) × c хранимый
bad = j[j.rel > 1e-9]
print("строк, где мой KL0 × c_хранимый ≠ f_хранимого:", len(bad), "из", len(j))
print(bad.groupby("ticker").size().to_dict())
print(bad.date.min(), bad.date.max())
print(bad.sort_values("rel", ascending=False).head(8)[["date", "ticker", "rv_m", "f_m", "f_r", "c", "rel"]].to_string())
