"""Р5-VER6: таблица 3.3, «преимущество к HAR-J, %»: разница между значением таблицы (из округлённых ячеек) и пересчётом из неокруглённых рядов."""
import pickle
from pathlib import Path

import pandas as pd

import w1_core as C

_, s19 = pickle.load(open(Path(__file__).parent / "w2_result.pkl", "rb"))
t = pd.read_csv(C.TAB / "TAB_ITOG_3.3.csv")
mx = 0
for _, r in t[t.столбец.str.contains("преимущество")].iterrows():
    h = int(r["столбец"].split("=")[1].split(":")[0])
    mine = 100 * (s19[("HAR-J", h)][0] - s19[(r["строка"], h)][0]) / s19[("HAR-J", h)][0]
    mx = max(mx, abs(mine - float(r["итоговый"])))
    print(r["строка"], h, "таблица", round(float(r["итоговый"]), 4), "из рядов", round(mine, 4))
print("максимальная разница, п.п.:", round(mx, 4))
