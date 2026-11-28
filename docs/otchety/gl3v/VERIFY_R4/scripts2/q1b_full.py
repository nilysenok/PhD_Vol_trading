"""Р4-V2 п.1: разбор расхождения full h1 (мой пересчёт против хранимого ряда T1s.S1.KL1.full.h1)."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q1_s1 import forecast, kl1, G, m17

f0 = forecast(pd.Timestamp("2026-02-27"), range(2017, 2027), 1)
ref = pd.read_parquet(G + "T1/T1s.S1.KL1.full.h1.parquet"); ref["date"] = pd.to_datetime(ref["date"])
k1 = kl1(f0)
j = k1.merge(ref, on=["date", "ticker"], suffixes=("_m", "_r"), how="outer", indicator=True)
print(j._merge.value_counts().to_dict())
r = j[j._merge == "right_only"]; print("только в хранимом:", r[["date", "ticker", "rv_r", "f_r", "c_r"]].to_string())
b = j[j._merge == "both"].copy()
b["rf"] = (b.f_m / b.f_r - 1).abs()      # f_m — KL0 мой, f_r — KL1 хранимый
b["rfc"] = (b.fc / b.f_r - 1).abs()
b["rc"] = (b.c_m / b.c_r - 1).abs()
b["y"] = b.date.dt.year
print(b.groupby("y")[["rfc", "rc"]].max())
print("дат с rc>1e-9:", b[b.rc > 1e-9].date.nunique(), "первая", b[b.rc > 1e-9].date.min(), "последняя", b[b.rc > 1e-9].date.max())
x = b.sort_values("date")
print(x[x.rc > 1e-9].head(3)[["date", "ticker", "tp_m", "c_m", "c_r"]])
print("мой c / хранимый c — уникальные по датам, 2022-01..:")
print(x[(x.date >= "2022-01-03") & (x.ticker == "SBER")][["date", "c_m", "c_r"]].head(8).to_string())
