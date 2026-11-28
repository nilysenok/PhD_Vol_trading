"""Р4-V3: рисунки 3.1-3.9 (FIG/FIG_ITOG_*.csv): итоговая равна пересчёту из рядов и таблице; подписи (версия, период, агрегация).
Использует v4_result_{HARJ|LGB}.pkl (резерв h22 в гибриде) и V из v11_t2019 (срез 2019)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
FIG = H.parents[1] / "FIG"
TAB = H.parents[1] / "TAB"
mode = sys.argv[1] if len(sys.argv) > 1 else "LGB"
res = pickle.load(open(H / f"v4_result_{mode}.pkl", "rb"))
sys.argv = [sys.argv[0]]
import v11_t2019 as T19  # noqa: E402  (печатает свои проверки; V — срез 2019)

V = T19.V
print("\n==== РИСУНКИ (резерв h22 в моём пересчёте:", mode, ") ====")


def num(x):
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return np.nan


def rd(n):
    return pd.read_csv(FIG / f"FIG_ITOG_3.{n}.csv")


def report(n, tot, bad, extra=""):
    print(f"РИС 3.{n}: точек {tot}, расхождений {bad} {extra}")


# 3.1-3.3: HAR-J, GJR (тест 2019) по одному горизонту; 3.4 — все три h
for n, hs in ((1, [1]), (2, [5]), (3, [22]), (4, [1, 5, 22])):
    d = rd(n)
    tot = bad = 0
    for _, r in d.iterrows():
        tot += 1
        mine = V[(r["ряд"], int(r["x"]))][0]
        if not abs(num(r["итоговая"]) - mine) <= 6e-5:
            bad += 1
            print("РАСХ", n, r["ряд"], r["x"], r["итоговая"], mine)
    report(n, tot, bad, f"; период: {d['период'].iloc[0]}")

# 3.5: средние по классам из итоговых ячеек (мои значения)
CL = {"Гибридная": ["Гибрид"], "Бустинг": ["XGBoost", "LightGBM"], "RNN": ["LSTM", "GRU"], "Классическая": ["HAR-J", "GJR-GARCH"]}
d = rd(5)
tot = bad = 0
for _, r in d.iterrows():
    tot += 1
    h = int(r["x"])
    mine = np.mean([V[(m, h)][0] for m in CL[r["ряд"]]])
    if not abs(num(r["итоговая"]) - mine) <= 6e-5:
        bad += 1
        print("РАСХ", 5, r["ряд"], h, r["итоговая"], mine)
report(5, tot, bad)

# 3.6: семь моделей x три h
d = rd(6)
tot = bad = 0
for _, r in d.iterrows():
    tot += 1
    mine = V[(r["ряд"], int(r["x"]))][0]
    if not (abs(num(r["итоговая"]) - mine) <= 6e-5):
        bad += 1
        print("РАСХ", 6, r["ряд"], r["x"], r["итоговая"], mine, r["статус"])
report(6, tot, bad)

# 3.7-3.9: по годам, М17 года (общие ключи; 2017 — свои ключи), + полная М17 из таблицы 3.6
for n, h in ((7, 1), (8, 5), (9, 22)):
    d = rd(n)
    tot = bad = 0
    t36 = pd.read_csv(TAB / "TAB_ITOG_3.6.csv")
    for _, r in d.iterrows():
        m, y = r["ряд"], int(r["x"])
        o = res[(m, h)]
        mine = o["own_yr_m17"][y] if y == 2017 else o["yr_m17"][y]
        tot += 1
        if not abs(num(r["итоговая"]) - mine) <= 6e-7:
            bad += 1
            print("РАСХ", n, m, y, r["итоговая"], round(mine, 6))
        if y == 2025 or y == 2017:
            if not np.isnan(num(r["полная_М17_табл_3.6"])):
                full = num(t36[(t36["строка"] == m) & (t36["столбец"] == f"H = {h}")]["итоговый"].iloc[0])
                tot += 1
                if abs(num(r["полная_М17_табл_3.6"]) - full) > 6e-7:
                    bad += 1
                    print("РАСХ полная", n, m, r["полная_М17_табл_3.6"], full)
    hy = d[d["ряд"] == "Гибрид"]["версия"].iloc[0]
    report(n, tot, bad, f"; версия гибрида в подписи: {hy}")
