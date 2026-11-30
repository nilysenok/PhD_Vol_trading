"""Первый прогон: кадр dev, сверка признаков и HG (время)."""
import pickle
import time

import numpy as np

import v10_core as C

t0 = time.time()
fr = C.frame("dev")
print("кадр", len(fr["key"]), "за", round(time.time() - t0, 1), "с")
A = pickle.loads((C.T4 / "T4C10H1.unit_h1_O.pkl").read_bytes())["u"]
ax = np.asarray(A["col"]["X"], float)
print("признаки: max|Δ| по столбцам (NaN на тех же местах)")
for j, c in enumerate(C.INT_COLS):
    a, b = fr["X"][:, j], ax[:, j]
    same_nan = bool((np.isnan(a) == np.isnan(b)).all())
    m = ~np.isnan(a) & ~np.isnan(b)
    print(f"  {c:7s} nan-совпали {same_nan} max|Δ| {np.abs(a[m] - b[m]).max():.2e} побитно {bool((C.bits(a[m]) == C.bits(b[m])).all())}")
print("lk max|Δ|", np.abs(fr["lk"] - np.asarray(A["col"]["lk"])).max(), "b0", np.abs(fr["b0"] - np.asarray(A["col"]["b0"])).max())
t0 = time.time()
ser, sn = C.h1_series(fr, ["HG"])
print("HG за", round(time.time() - t0, 1), "с; побитно с автором:", int((C.bits(ser["HG"]) != C.bits(A["series"]["HG"])).sum()), "строк различаются; max|Δ|", np.abs(ser["HG"] - A["series"]["HG"]).max())
print([(s["year"], s["active"], s["point"], s["won"], s["n_dates"]) for s in sn["HG"]])
print(A["snaps"]["HG"])
