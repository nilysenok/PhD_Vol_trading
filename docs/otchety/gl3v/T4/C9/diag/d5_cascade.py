"""C9 диагностика каскада горизонтов (arhitektor, Р7-ARH9, (71)); только dev, сохранённые ряды; stdout.
h5: F5c = P5½^(1−κ)·F1^κ, F1 = HH½ (гибрид h1). Контроль «каскад без M10»: F1 заменён пулом ядер h1 √(HAR-J КЛ1 · L)
(те же ядра, без поправок D1 и C7) — проверяет, что выигрыш несут внутренние M10-механизмы h1.
h22: F22c = M22^(1−κ)·F5^κ для F5 = P5½ и F5 = F5c (рекурсия); контроль — F5 без M10 (P5½ над пулом ядер h1).
Доверие по состоянию: κ свой для PIT-терциля σ.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d5_cascade.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

u1 = C.unit("T4C8H1.unit_h1_O.pkl")
u5 = C.unit("T4C8H5.unit_h5_O.pkl")
u22 = C.unit("T4C8H22.unit_h22_O.pkl")
k1, k5, k22 = u1["key"], u5["key"], u22["key"]


def to_key(k_from, v, k_to, fill):
    df = pd.DataFrame({"date": k_from["date"], "ticker": k_from["ticker"], "v": v})
    m = k_to[["date", "ticker"]].merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = ~m["v"].isna().to_numpy()
    return np.where(ok, m["v"].to_numpy(), fill), ok


F1 = C.as_ln(u1["series"]["F"])
P1core = 0.5 * (C.as_ln(u1["col"]["lf0"]) + C.as_ln(u1["col"]["ll"]))
print("h1: М17 HH½", round(C.m17(k1, C.qlike(k1["y"].to_numpy(), F1)), 5), "пул ядер h1", round(C.m17(k1, C.qlike(k1["y"].to_numpy(), P1core)), 5))

# ---- h5
y5 = k5["y"].to_numpy()
P5 = C.as_ln(u5["series"]["F"])
f1_5, ok = to_key(k1, F1, k5, P5)
c1_5, _ = to_key(k1, P1core, k5, P5)
print("\n######## h5; строк с h1:", ok.sum(), "из", len(ok))
print(C.HEAD)


def add(k, y, h, name, lf, base, bn):
    print(C.fmt(C.row(k, y, base, lf, h, name, bn)))


F5c = (2 * P5 + f1_5) / 3
F5c_noM10 = (2 * P5 + c1_5) / 3
add(k5, y5, 5, "F5c = P5½^⅔·F1^⅓", F5c, P5, "P5½")
add(k5, y5, 5, "каскад без M10: P5½^⅔·(пул ядер h1)^⅓", F5c_noM10, P5, "P5½")
add(k5, y5, 5, "F5c против каскада без M10", F5c, F5c_noM10, "без M10")
st5, _ = C.pit_state_sigma(k5, y5, 5)
w = C.pit_weight(k5, y5, P5, f1_5)[0]
add(k5, y5, 5, "PIT κ", (1 - w) * P5 + w * f1_5, P5, "P5½")
ws = C.pit_weight_state(k5, y5, P5, f1_5, st5)
add(k5, y5, 5, "PIT κ по состоянию σ", (1 - ws) * P5 + ws * f1_5, P5, "P5½")
add(k5, y5, 5, "κ по состоянию против общего κ", (1 - ws) * P5 + ws * f1_5, (1 - w) * P5 + w * f1_5, "PIT κ")
print("κ по состоянию (среднее по годам):", pd.DataFrame({"yr": pd.to_datetime(k5["date"]).dt.year, "st": st5, "w": ws}).groupby(["st", "yr"])["w"].mean().unstack().round(2).to_string())

# ---- h22
y22 = k22["y"].to_numpy()
M22 = C.as_ln(u22["series"]["M22"])
p5_22, ok22 = to_key(k5, P5, k22, M22)
f5c_22, _ = to_key(k5, F5c, k22, M22)
f5n_22, _ = to_key(k5, F5c_noM10, k22, M22)
print("\n######## h22; строк с h5:", ok22.sum(), "из", len(ok22))
print(C.HEAD)
for kap in (1 / 3, 0.5):
    add(k22, y22, 22, f"M22^(1−κ)·P5½^κ, κ={kap:.2f}", (1 - kap) * M22 + kap * p5_22, M22, "M22")
    add(k22, y22, 22, f"M22^(1−κ)·F5c^κ, κ={kap:.2f} (рекурсия)", (1 - kap) * M22 + kap * f5c_22, M22, "M22")
    add(k22, y22, 22, f"рекурсия без M10, κ={kap:.2f}", (1 - kap) * M22 + kap * f5n_22, M22, "M22")
    add(k22, y22, 22, f"рекурсия против без M10, κ={kap:.2f}", (1 - kap) * M22 + kap * f5c_22, (1 - kap) * M22 + kap * f5n_22, "без M10")
w22 = C.pit_weight(k22, y22, M22, f5c_22)[0]
add(k22, y22, 22, "PIT κ M22→F5c", (1 - w22) * M22 + w22 * f5c_22, M22, "M22")
st22, _ = C.pit_state_sigma(k22, y22, 22)
ws22 = C.pit_weight_state(k22, y22, M22, f5c_22, st22)
add(k22, y22, 22, "PIT κ по состоянию σ M22→F5c", (1 - ws22) * M22 + ws22 * f5c_22, M22, "M22")
add(k22, y22, 22, "κ по состоянию против общего κ", (1 - ws22) * M22 + ws22 * f5c_22, (1 - w22) * M22 + w22 * f5c_22, "PIT κ")
print("PIT κ h22 по годам:", pd.Series(w22).groupby(pd.to_datetime(k22["date"]).dt.year.to_numpy()).mean().round(3).to_dict())
f5p = C.shift_sessions(k22, f5c_22, 252, fill=M22)
add(k22, y22, 22, "плацебо: M22^⅔·F5c₋₂₅₂^⅓", (2 * M22 + f5p) / 3, M22, "M22")
lev = pd.Series(f5c_22 - M22).groupby(k22["ticker"].to_numpy()).transform(lambda v: v.shift(1).rolling(252, min_periods=60).mean()).fillna(0).to_numpy()
add(k22, y22, 22, "M22^⅔·F5c^⅓ против того же уровня", (2 * M22 + f5c_22) / 3, M22 + lev / 3, "M22+⅓уровень")
