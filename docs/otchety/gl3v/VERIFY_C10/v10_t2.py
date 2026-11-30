"""Второй прогон: все ряды h1 dev и h22 dev против автора."""
import pickle
import time

import numpy as np

import v10_core as C
import v10_h22 as H

t0 = time.time()
fr = C.frame("dev")
A = pickle.loads((C.T4 / "T4C10H1.unit_h1_O.pkl").read_bytes())["u"]
ser, sn = C.h1_series(fr, ["HG", "HGp", "INT", "INTn", "INTl", "INTg", "INTp", "INT+", "F1", "F1p", "F1l"])
print("h1 за", round(time.time() - t0, 1))
for k, v in ser.items():
    a = np.asarray(A["series"][k], float)
    print(f"  {k:5s} различается строк {int((C.bits(v) != C.bits(a)).sum()):6d} max|Δ| {np.abs(v - a).max():.2e}")
print("C1k author vs C8 unit:", np.abs(A["series"]["C1k"] - C.c8_unit(1)[2]["series"]["C1k"]).max())

t0 = time.time()
f22 = H.frame22("dev")
B = pickle.loads((C.T4 / "T4C10H22.unit_h22_O.pkl").read_bytes())["u"]
s22 = H.series22(f22)
print("h22 за", round(time.time() - t0, 1), "n_in", f22["n_in"])
for k, v in s22.items():
    if k.startswith("_"):
        continue
    a = np.asarray(B["series"].get(k, B["col"].get(k)), float) if k in B["series"] else None
    if a is None:
        continue
    nn = np.isnan(v) != np.isnan(a)
    print(f"  {k:6s} различается {int((C.bits(np.nan_to_num(v)) != C.bits(np.nan_to_num(a))).sum()):6d}, nan-различий {int(nn.sum())} max|Δ| {np.nanmax(np.abs(v - a)):.2e}")
print("dir column check:", np.nanmax(np.abs(s22["DIR22"] - B["col"]["dir"])))
