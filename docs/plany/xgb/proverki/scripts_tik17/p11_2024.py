"""Дополнительно: 2024 год, h1: разность потерь T12_17o·T2p − T12_16s·T2p по бумагам (где +0,0128 у M17) — VTBR (консолидация акций июль 2024, v0 до −8,7).
Запуск: python3 -W ignore p11_2024.py"""
import numpy as np, pandas as pd
from lib17 import *
from loss17 import *

la, lb = losses(load("T12_17o", 1)), losses(load("T12_16s", 1))
m = la[["ticker", "date", "year", "L"]].merge(lb[["ticker", "date", "L"]], on=["ticker", "date"], suffixes=("_a", "_b"))
for y in (2024,):
    s = m[m["year"] == y].groupby("ticker")[["L_a", "L_b"]].mean()
    s["dL"] = s["L_a"] - s["L_b"]
    print(y, s.round(4).sort_values("dL", ascending=False).head(4).to_string())
    print("M17 2024 разность:", round(float(s["dL"].mean()), 5), "; без VTBR:", round(float(s.drop("VTBR")["dL"].mean()), 5))
s = m[(m["year"] == 2024) & (m["ticker"] == "VTBR")].copy()
s["mon"] = s["date"].dt.to_period("M")
print("VTBR 2024 по месяцам dL:", s.groupby("mon").apply(lambda g: (g["L_a"] - g["L_b"]).mean()).round(3).to_dict())
