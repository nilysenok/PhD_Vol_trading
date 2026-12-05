"""Дополнительно: где сосредоточены |v0| > 3 в 2024–2025 (по датам и бумагам); сколько строк прогнозного года 2025 затронуто; тот же счёт для rv (соседние дни).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p9_vybrosy2025.py"""
import numpy as np, pandas as pd
from lib17 import *

df = panel()
b = df[(df["v0"].abs() > 3) & (df["date"] >= "2024-01-01")]
print("строк:", len(b), "; по месяцам:", b.groupby(b["date"].dt.to_period("M")).size().to_dict())
print("по бумагам 2025:", b[b["date"] >= "2025-01-01"].groupby("ticker").size().to_dict())
bd = b.groupby("date").size().sort_values(ascending=False)
print("даты с наибольшим числом бумаг:", {str(k)[:10]: int(v) for k, v in bd.head(8).items()})
d25 = df[df["date"] >= "2025-01-01"]
print("строк 2025 всего:", len(d25), "; с |v0| > 3:", int((d25["v0"].abs() > 3).sum()))
for t in ("VTBR", "SBER", "TATN", "RTKM"):
    g = df[(df["ticker"] == t) & (df["date"] >= "2024-06-15") & (df["date"] <= "2024-08-15")]
    print(t, "jun-aug 2024: min/max volume", float(g["volume"].min()), float(g["volume"].max()), "; v0 min/max", round(float(g["v0"].min()), 2), round(float(g["v0"].max()), 2))
g = df[(df["date"] >= "2025-01-01")]
print("2025: volume медиана по месяцам (все бумаги) — относительно января:", (g.groupby(g["date"].dt.month)["volume"].median() / g[g["date"].dt.month == 1]["volume"].median()).round(2).to_dict())
