"""C9 диагностика h1 (arhitektor, Р7-ARH9, (71)); только dev, сохранённые ряды; stdout.
База — HH½ (F цикла 8). Ряды: B0 = D1∘L, LIN = C7∘HAR-J, F⁰ = HAR-J + КЛ1, L, X, GBM (C8 col);
D1H = D1∘HAR-J (диагностика C7, `T4C7H1`); F5 = гибрид h5 P5½ (C8, по ключу date, ticker).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d3_h1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

u = C.unit("T4C8H1.unit_h1_O.pkl")
k = u["key"]
y = k["y"].to_numpy()
u7 = C.unit("T4C7H1.unit_h1_O.pkl")
assert u7["key"][["date", "ticker", "tp"]].equals(k[["date", "ticker", "tp"]])
s = {
    "HH½": C.as_ln(u["series"]["F"]),
    "B0": C.as_ln(u["col"]["lb0"]),
    "LIN": C.as_ln(u["col"]["llin"]),
    "F0": C.as_ln(u["col"]["lf0"]),
    "L": C.as_ln(u["col"]["ll"]),
    "X": C.as_ln(u["col"]["lx"]),
    "D1H": C.as_ln(u7["series"]["D1H"]),
}
u5 = C.unit("T4C8H5.unit_h5_O.pkl")
k5 = u5["key"]
df = pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], "v": C.as_ln(u5["series"]["F"])})
m = k[["date", "ticker"]].merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
ok = ~m["v"].isna().to_numpy()
print("строк h1 с прогнозом h5:", ok.sum(), "из", len(ok))
s["F5"] = np.where(ok, m["v"].to_numpy(), s["HH½"])
print("М17 dev:", {n: round(C.m17(k, C.qlike(y, v)), 5) for n, v in s.items()})
ly = np.log(y)
U = pd.DataFrame({n: ly - v for n, v in s.items()})
print("mean ln(y/F):", U.mean().round(3).to_dict())
print("corr ошибок:\n", U.corr().round(4).to_string())
print("\n" + C.HEAD)
base = s["HH½"]


def add(name, lf, b=base, bn="HH½"):
    print(C.fmt(C.row(k, y, b, lf, 1, name, bn)))


add("√(F0·L) — пул ядер", 0.5 * (s["F0"] + s["L"]))
add("D1H", s["D1H"])
add("(B0·LIN·D1H)^⅓", (s["B0"] + s["LIN"] + s["D1H"]) / 3)
add("√(D1H·LIN)", 0.5 * (s["D1H"] + s["LIN"]))
add("(B0·LIN·X)^⅓", (s["B0"] + s["LIN"] + s["X"]) / 3)
add("√(HH½·F5)", 0.5 * (base + s["F5"]))
lf, ws = C.half_weights(k, y, base, s["F5"])
print("HH½→F5: оракул", ws[2], "(б-П)", ws[:2])
add("(б-П) HH½→F5", lf)
w, _ = C.pit_weight(k, y, base, s["F5"])
add("PIT-вес HH½→F5", (1 - w) * base + w * s["F5"])
print("\n--- корректоры: насколько поправки D1 и C7 аддитивны (Δ ln F поправок)")
cD1_L = s["B0"] - s["L"]
cC7_H = s["LIN"] - s["F0"]
cD1_H = s["D1H"] - s["F0"]
print("corr(cD1 над L, cD1 над H):", round(np.corrcoef(cD1_L, cD1_H)[0, 1], 3), "corr(cD1_L, cC7_H):", round(np.corrcoef(cD1_L, cC7_H)[0, 1], 3))
print("sd поправок:", {n: round(float(np.std(v)), 4) for n, v in (("cD1_L", cD1_L), ("cC7_H", cC7_H), ("cD1_H", cD1_H))})
pool = 0.5 * (s["F0"] + s["L"])
add("пул ядер + ½(cD1_L + cC7_H) ≡ HH½", pool + 0.5 * (cD1_L + cC7_H), pool, "пул ядер")
add("пул ядер + cC7_H (C7 над пулом, перенос)", pool + cC7_H, pool, "пул ядер")
add("пул ядер + cD1_L + cC7_H (полная сумма)", pool + cD1_L + cC7_H)
add("пул ядер + ½cD1_L + cC7_H", pool + 0.5 * cD1_L + cC7_H)
print("\n--- уровень по состоянию над HH½ (PIT)")
st, _ = C.pit_state_sigma(k, y, 1)
lcs, lca = C.pit_state_level(k, y, base, st, 1)
add("HH½·c_all", base + lca)
add("HH½·c_σ", base + lcs)
