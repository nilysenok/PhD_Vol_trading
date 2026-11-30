"""C9 диагностика h22: эконометрическое ядро над HS22 (arhitektor, Р7-ARH9, (71)); только dev, сохранённые ряды; stdout.
HS22 = M22^⅔·P5½^⅓. Ядро HJ1 = HAR-J FINAL h22 + КЛ1 (KAL, PIT, пул расширяющийся), HJ0 = то же без КЛ.
(1) HSJ = (M22·P5½·HJ1)^⅓ = HS22·(HJ1/M22)^⅓ — ядро как третий член пула; контроли: тот же уровень, HJ1 со сдвигом 252.
(2) LV22(λ) = HS22 + λ·m̄, m̄ — среднее ln(HJ1/HS22) по 252 прошлым строкам бумаги: уровень от ядра без параметров и без y,
    динамика от ML и горизонта (ответ на ошибку закрепления уровня, INV_P22); плацебо — m̄ по HJ1 со сдвигом 252.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d7_h22core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

u5 = C.unit("T4C8H5.unit_h5_O.pkl")
u22 = C.unit("T4C8H22.unit_h22_O.pkl")
k5, k = u5["key"], u22["key"]
y = k["y"].to_numpy()
M22 = C.as_ln(u22["series"]["M22"])
df = pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], "v": C.as_ln(u5["series"]["F"])})
mm = k[["date", "ticker"]].merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
P5 = np.where(mm["v"].isna(), M22, mm["v"].to_numpy())
HJ1 = C.kal("HARJ", "KL1", 22, k)
uc5 = C.unit("T4C5H22.unit_h22_O.pkl")
assert uc5["key"][["date", "ticker"]].equals(k[["date", "ticker"]])
HJ0 = C.as_ln(uc5["series"]["H"])
HS = (2 * M22 + P5) / 3
tk = k["ticker"].to_numpy()


def roll(v):
    return pd.Series(v).groupby(tk).transform(lambda s: s.shift(1).rolling(252, min_periods=60).mean()).fillna(0).to_numpy()


def add(name, lf, base=HS, bn="HS22"):
    print(C.fmt(C.row(k, y, base, lf, 22, name, bn)))


print("М17 dev:", {n: round(C.m17(k, C.qlike(y, v)), 5) for n, v in (("M22", M22), ("HS22", HS), ("HJ1", HJ1), ("HJ0", HJ0))})
U = pd.DataFrame({"M22": np.log(y) - M22, "HS22": np.log(y) - HS, "HJ1": np.log(y) - HJ1})
print("corr ошибок:", U.corr().round(3).to_dict())
print(C.HEAD)
add("HJ1 против HS22", HJ1)
HSJ = (M22 + P5 + HJ1) / 3
add("HSJ = (M22·P5½·HJ1)^⅓", HSJ)
add("HSJ против M22", HSJ, M22, "M22")
add("HSJ против того же уровня", HSJ, HS + roll(HJ1 - M22) / 3, "HS22+⅓уровень(HJ1−M22)")
hjp = C.shift_sessions(k, HJ1, 252, fill=M22)
add("HSJp: HJ1 сдвинут на 252", (M22 + P5 + hjp) / 3)
add("HSJ0 = (M22·P5½·HJ0)^⅓ (ядро без КЛ1)", (M22 + P5 + HJ0) / 3)
for lam in (1 / 3, 0.5, 1.0):
    add(f"LV22 λ={lam:.2f}", HS + lam * roll(HJ1 - HS))
add("LV22 λ=0.50, плацебо HJ1₋₂₅₂", HS + 0.5 * roll(hjp - HS))
add("LV22 λ=0.50 по HJ0 (без КЛ1)", HS + 0.5 * roll(HJ0 - HS))
add("LV22 λ=0.50 против плацебо", HS + 0.5 * roll(HJ1 - HS), HS + 0.5 * roll(hjp - HS), "плацебо")
add("LV22 λ=0.50 против M22", HS + 0.5 * roll(HJ1 - HS), M22, "M22")
yr = pd.to_datetime(k["date"]).dt.year.to_numpy()
print("средний m̄ = ln(HJ1/HS22) по годам:", pd.Series(roll(HJ1 - HS)).groupby(yr).mean().round(3).to_dict())
print("mean ln(y/F) по годам:", U.groupby(yr).mean().round(3).to_dict())
