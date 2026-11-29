"""C8 диагностика 3 (arhitektor, Р6-ARH8, (71)): h22 — пул каналов M = √(X·L) (X = XGBoost `T2S2.K3`, L = LightGBM `T3c3.F3`) против B0 = L, по годам;
трёхсторонний оракул (HAR-C h22, X, L) с честной половиной; h1 — пара B0 → LIN по годам 2018–2021. Только чтение; пишет stdout.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/diag/d3_h22.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d1_mix as D  # noqa: E402
import d2_chan as C  # noqa: E402  (печатает свой отчёт при импорте)


def years_tab(k, la, lb, label):
    y = k["y"].to_numpy()
    yrs = pd.to_datetime(k["date"]).dt.year.to_numpy()
    out = {}
    for yr in sorted(set(yrs)):
        m = yrs == yr
        a = D.m17(k[m], D.qlike(y[m], la[m]))
        b = D.m17(k[m], D.qlike(y[m], lb[m]))
        out[int(yr)] = round(100 * (1 - b / a), 2)
    tick = []
    for tk in sorted(k["ticker"].unique()):
        m = (k["ticker"] == tk).to_numpy()
        tick.append(D.qlike(y[m], lb[m]).mean() < D.qlike(y[m], la[m]).mean())
    print(f"  {label}: к базе по годам, %: {out}; бумаг лучше {sum(tick)} из {len(tick)}")


def simplex_half(k, mats, names):
    y = k["y"].to_numpy()
    dates = pd.to_datetime(k["date"])
    half = (dates <= dates.drop_duplicates().sort_values().iloc[k["date"].nunique() // 2]).to_numpy()
    w1, _ = D.simplex_oracle(k[half], y[half], [m[half] for m in mats])
    w2, _ = D.simplex_oracle(k[~half], y[~half], [m[~half] for m in mats])
    X = np.column_stack(mats)
    lf = np.where(half, (X * w2).sum(1), (X * w1).sum(1))
    w, v = D.simplex_oracle(k, y, mats)
    print(f"  оракул {names}: w {np.round(w, 3).tolist()}, М17 {v:.6f}; (б-П) w1 {np.round(w1, 3).tolist()}, w2 {np.round(w2, 3).tolist()}, М17 {D.m17(k, D.qlike(y, lf)):.6f}")
    return lf


print("\n######## d3: h22")
k, s = C.frame_aligned(22)
y = k["y"].to_numpy()
b0 = D.m17(k, D.qlike(y, s["B0"]))
ly = np.log(y)
U = pd.DataFrame({n: ly - s[n] for n in ("F0", "Xc", "Lc", "Mc", "ANC")})
print("  corr ошибок h22 (каналы C7), пул:\n", U.corr().round(4).to_string())
r = D.dm(k, D.qlike(y, s["Mc"]), D.qlike(y, s["B0"]), 22)
print(f"  M (0 параметров) к B0: М17 {D.m17(k, D.qlike(y, s['Mc'])):.6f} против {b0:.6f}; DM {r}")
years_tab(k, s["B0"], s["Mc"], "M против B0")
years_tab(k, s["B0"], s["ANC"], "ANC C7 против B0")
years_tab(k, s["F0"], s["ANC"], "ANC C7 против F0")
lf = simplex_half(k, [s["F0"], s["Xc"], s["Lc"]], "(HAR-C22, X, L)")
print("  (б-П) трёхсторонний к B0:", D.dm(k, D.qlike(y, lf), D.qlike(y, s["B0"]), 22), f"М17 {D.m17(k, D.qlike(y, lf)):.6f}")
years_tab(k, s["B0"], lf, "(б-П) трёхсторонний против B0")
lf2 = simplex_half(k, [s["Lc"], s["Mc"]], "(L, M)")
years_tab(k, s["B0"], lf2, "(б-П) L→M против B0")
r2 = D.dm(k, D.qlike(y, s["Mc"]), D.qlike(y, s["F0"]), 22)
print(f"  M к F0 (ядру HAR-C22): {r2}")

print("\n######## d3: h1, B0 → LIN по годам и бумагам")
k1, s1 = C.frame_aligned(1)
y1 = k1["y"].to_numpy()
half_mix = 0.53 * s1["B0"] + 0.47 * s1["LIN"]
years_tab(k1, s1["B0"], half_mix, "оракул w 0,47 против B0")
years_tab(k1, s1["B0"], s1["LIN"], "LIN против B0")
years_tab(k1, s1["B0"], 0.74 * s1["B0"] + 0.26 * s1["F0"], "B0→F⁰ w 0,26 против B0")

print("\n######## d3: h5, ANC и пул ядра с L")
k5, s5 = C.frame_aligned(5)
years_tab(k5, s5["F0"], s5["ANC"], "ANC против F0")
years_tab(k5, s5["F0"], s5["Lc"], "L против F0")
years_tab(k5, s5["ANC"], s5["Lc"], "L против ANC")
lf5 = simplex_half(k5, [s5["F0"], s5["Lc"]], "(HAR-C, L)")
years_tab(k5, s5["F0"], lf5, "(б-П) HAR-C→L против F0")
years_tab(k5, s5["ANC"], lf5, "(б-П) HAR-C→L против ANC")
y5 = k5["y"].to_numpy()
print("  (б-П) HAR-C→L к ANC:", D.dm(k5, D.qlike(y5, lf5), D.qlike(y5, s5["ANC"]), 5))
