"""VUPR HAR-J h22: свой обучающий код; база (dwm) против T1c10.J1b.KL0, кандидат N1 (w, m, доля скачка) против ряда автора; решение (42), устойчивость, сложность; контроль без скачка."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

H = 22
base_ref = V.read_pq(V.R + "/T1/T1c10.J1b.KL0.dev.h22.parquet")
mb = V.harj_series("dwm")
print("база: моя vs T1c10.J1b", V.cmp_frames(mb, base_ref))
mc = V.harj_series("w_m")
print("N1 (мой ряд)")
# ряд автора N1 (UPR8 не импортируется; HAR-J ряды автора лежат в decisions как числа, файлов рядов HJ в UPR8/ нет) — сверка по числам decisions
Lb = V.loss_series([mb], H, "KL0")
Lc = V.loss_series([mc], H, "KL0")
L = V.pair(Lc, Lb)
r = V.decide(L, H)
st = V.stability(L)
print("M17 база %.6f, N1 %.6f, потеря %.4f %%, p90 %.4f %%, (42) %s" % (r["m17_b"], r["m17_a"], r["loss"], r["p90"], r["ok42"]), "n_rows", r["n_rows"])
print("бумаг ≤1%%: %d/17; лет ≤1%%: %d/5; кризис 2020-02…04: %.4f %%" % (st["tickers_ok"], st["years_ok"], st["crisis2020"]))
print("по годам:", {k: round(v, 3) for k, v in st["y"].items()})
print("по бумагам (худшие):", sorted(((round(v, 3), k) for k, v in st["t"].items()), reverse=True)[:4])
# чувствительность к seed/B
for sd in (1, 2, 3):
    print("  seed", sd, "B=2000 p90 %.4f" % V.boot_upper(L, H, 2000, sd)["p90"])
print("  seed 2811 B=10000 p90 %.4f" % V.boot_upper(L, H, 10000, 2811)["p90"])
# сложность: параметры = наклоны + свободные члены (17 бумаг); признаки
print("сложность: база 3 RV + 1 скачок + 17 = 21 парам., 4 призн.; N1: 2 RV + 1 скачок + 17 = 20 парам., 3 призн.; сокращение призн. 25 %, парам. 4.8 %")
# контроль Ж-323: без скачка — другой ряд (должно быть заметно хуже/иначе)
mn = V.harj_series("w_m", jump=False)
Ln = V.loss_series([mn], H, "KL0")
Ln2 = V.pair(Ln, Lb)
rn = V.decide(Ln2, H)
print("контроль «w, m без скачка» (HAR-RV): M17 %.6f, потеря %.4f %%, p90 %.4f %%, (42) %s" % (rn["m17_a"], rn["loss"], rn["p90"], rn["ok42"]))
mn1 = V.harj_series("dwm", jump=False)
Ln1 = V.pair(V.loss_series([mn1], H, "KL0"), Lb)
rn1 = V.decide(Ln1, H)
print("контроль «база без скачка»: M17 %.6f, потеря %.4f %%, (42) %s" % (rn1["m17_a"], rn1["loss"], rn1["ok42"]))
mc.to_parquet(os.path.join(os.path.dirname(__file__), "out_HJ22_N1_mine.parquet"))
