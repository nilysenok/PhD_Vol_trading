"""C9 диагностика h5 (arhitektor, Р7-ARH9, (71)); только dev, сохранённые ряды; stdout.
База — P5½ (F цикла 8). Ряды: F⁰ = HAR-C + КЛ1, L = `T3S2.R2` + КЛ1, X (C8), HAR-J + КЛ1 h5 (KAL),
F1 = гибрид h1 HH½ (C8, по ключу), F22 = гибрид h22 M22 (C8, по ключу; где нет — F).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d2_h5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

u = C.unit("T4C8H5.unit_h5_O.pkl")
k = u["key"]
y = k["y"].to_numpy()
s = {
    "P5½": C.as_ln(u["series"]["F"]),
    "F0": C.as_ln(u["col"]["lf0"]),
    "L": C.as_ln(u["col"]["ll"]),
    "X": C.as_ln(u["col"]["lx"]),
    "B0c7": C.as_ln(u["col"]["lb0"]),
    "HJ1": C.kal("HARJ", "KL1", 5, k),
}


def by_key(name, h):
    uu = C.unit(name)
    kk = uu["key"]
    df = pd.DataFrame({"date": kk["date"], "ticker": kk["ticker"], "v": C.as_ln(uu["series"]["F"])})
    m = k[["date", "ticker"]].merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = ~m["v"].isna().to_numpy()
    print(f"строк h5 с прогнозом h{h}: {ok.sum()} из {len(ok)}")
    return np.where(ok, m["v"].to_numpy(), s["P5½"]), ok


s["F1"], ok1 = by_key("T4C8H1.unit_h1_O.pkl", 1)
s["F22"], ok22 = by_key("T4C8H22.unit_h22_O.pkl", 22)
print("М17 dev:", {n: round(C.m17(k, C.qlike(y, v)), 5) for n, v in s.items()})
ly = np.log(y)
U = pd.DataFrame({n: ly - v for n, v in s.items()})
print("mean ln(y/F):", U.mean().round(3).to_dict())
print("corr ошибок:\n", U.corr().round(3).to_string())
print("\n" + C.HEAD)
base = s["P5½"]


def add(name, lf, b=base, bn="P5½"):
    print(C.fmt(C.row(k, y, b, lf, 5, name, bn)))


for n in ("F0", "L", "HJ1", "F1", "F22"):
    add(n, s[n])
add("√(P5½·F1)", 0.5 * (base + s["F1"]))
add("(F0·L·F1)^⅓", (s["F0"] + s["L"] + s["F1"]) / 3)
add("√(P5½·F22)", 0.5 * (base + s["F22"]))
add("(F0·L·F22)^⅓", (s["F0"] + s["L"] + s["F22"]) / 3)
add("(P5½·F1·F22)^⅓", (base + s["F1"] + s["F22"]) / 3)
add("(F0·L·HJ1)^⅓", (s["F0"] + s["L"] + s["HJ1"]) / 3)
add("(F0·L·X)^⅓", (s["F0"] + s["L"] + s["X"]) / 3)
f1p = C.shift_sessions(k, s["F1"], 252, fill=base)
add("√(P5½·F1₋₂₅₂) плацебо", 0.5 * (base + f1p))
for nm, other in (("F1", s["F1"]), ("F22", s["F22"])):
    lf, ws = C.half_weights(k, y, base, other)
    print(f"P5½→{nm}: оракул w {ws[2]}; (б-П) половины {ws[0]} / {ws[1]}")
    add(f"(б-П) P5½→{nm}", lf)
    w, _ = C.pit_weight(k, y, base, other)
    print("  PIT-вес по годам:", pd.Series(w).groupby(pd.to_datetime(k["date"]).dt.year.to_numpy()).mean().round(3).to_dict())
    add(f"PIT-вес P5½→{nm}", (1 - w) * base + w * other)
lev = pd.Series(s["F1"] - base).groupby(k["ticker"].to_numpy()).transform(lambda v: v.shift(1).rolling(252, min_periods=60).mean()).fillna(0).to_numpy()
add("√(P5½·F1) против того же уровня", 0.5 * (base + s["F1"]), base + 0.5 * lev, "P5½+½уровень")

print("\n--- уровень по состоянию над P5½ (PIT, помесячно)")
st, _ = C.pit_state_sigma(k, y, 5)
for kind in ("arith", "logn"):
    lcs, lca = C.pit_state_level(k, y, base, st, 5, kind=kind)
    add(f"P5½·c_all [{kind}]", base + lca)
    add(f"P5½·c_σ [{kind}]", base + lcs)
print("\n--- годы: mean ln(y/F)")
print(U.groupby(pd.to_datetime(k["date"]).dt.year.to_numpy()).mean().round(3).to_string())
