"""VUPR LightGBM h5: база T3S4.h5.K2 (250 деревьев, F15, refit 2, без ES) и кандидат 175 деревьев — свой цикл (vlib.lgb_series), 3 зерна; сверка с рядами; (42) против базы и точной T3S2.R2; устойчивость."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

R, U, h = V.R, V.R + "/UPR8", 5
SEEDS = V.SEEDS
t0 = time.time()
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf
spec = S2.spec_of(f3.STATE)[0]
mat = eng.matrix(lf.H, spec["feat"], "full")
print("матрица", len(mat[0]), "%.0f с" % (time.time() - t0))
base_m, cand_m, cinfo = [], [], []
for s in SEEDS:
    base_m.append(V.lgb_series(s, 250, mat=mat))
    cand_m.append(V.lgb_series(s, 175, mat=mat, info=cinfo))
    print(" зерно", s, "%.0f с" % (time.time() - t0))
cand_a = [V.read_pq(f"{U}/UPR8.LG5.GF175_dev_s{s}.parquet") for s in SEEDS]
base_a = [V.read_pq(f"{R}/T3/T3S4.h5.K2.h5.s{s}.parquet") for s in SEEDS]
ex = [V.read_pq(f"{R}/T3/T3S2.R2.h5.s{s}.parquet") for s in SEEDS]
for s, m, a in zip(SEEDS, cand_m, cand_a):
    print(" кандидат s%d: моя vs автор:" % s, V.cmp_frames(V.with_tp(m, h), a))
for s, m, a in zip(SEEDS, base_m, base_a):
    print(" база s%d: моя vs файл базы:" % s, V.cmp_frames(V.with_tp(m, h), a))
for tag, cs, bs in (("мои ряды", cand_m, base_m), ("ряды автора", cand_a, base_a)):
    Lc, Lb = V.loss_series(cs, h, "KL1"), V.loss_series(bs, h, "KL1")
    L = V.pair(Lc, Lb)
    r, st = V.decide(L, h), V.stability(L)
    print("[%s] M17 база %.6f cand %.6f потеря %.4f%% p90 %.4f%% (42) %s | бумаг %d/17 лет %d/5 кризис2020 %.3f%% | years %s" % (
        tag, r["m17_b"], r["m17_a"], r["loss"], r["p90"], r["ok42"], st["tickers_ok"], st["years_ok"], st["crisis2020"], {k: round(float(v), 3) for k, v in st["y"].items()}))
    print("   бумаги >1%:", sorted(((round(v, 2), k) for k, v in st["t"].items() if v > 1.0), reverse=True), "| граница 14-й:", sorted(round(v, 3) for v in st["t"].values())[13:15])
    if tag == "мои ряды":
        Le = V.loss_series(ex, h, "KL1")
        L2 = V.pair(Lc, Le)
        r2, st2 = V.decide(L2, h), V.stability(L2)
        print("   против точной R2: M17 %.6f потеря %.4f%% p90 %.4f%% (42) %s | бумаг %d/17 лет %d/5 кризис %.3f%%" % (r2["m17_b"], r2["loss"], r2["p90"], r2["ok42"], st2["tickers_ok"], st2["years_ok"], st2["crisis2020"]))
        for sd in (1, 2, 3):
            print("   чувствительность p90 база seed %d: %.4f; точная: %.4f" % (sd, V.boot_upper(L, h, 2000, sd)["p90"], V.boot_upper(L2, h, 2000, sd)["p90"]))
        # сводка по одному зерну (№ 221 а): потеря по зерну 42 против среднего потерь зёрен
        L42 = V.pair(V.loss_series([cand_m[0]], h, "KL1"), V.loss_series([base_m[0]], h, "KL1"))
        print("   одно зерно 42 вместо трёх: потеря %.4f%% (три зерна: %.4f%%)" % (V.decide(L42, h)["loss"], r["loss"]))
        for i, s in enumerate(SEEDS):
            Ls = V.pair(V.loss_series([cand_m[i]], h, "KL1"), V.loss_series([base_m[i]], h, "KL1"))
            print("     зерно %d: потеря %.4f%%" % (s, V.pct(V.m17(Ls, "a"), V.m17(Ls, "b"))))
print("сложность кандидата: деревья %s, листья/дерево 8 -> %d листьев/модель (=8*175)" % (sorted({x["trees"] for x in cinfo}), 8 * 175), "n_fit", sorted({(x["A"], x["n_fit"], x["fit_tp_max"]) for x in cinfo}))
print("итого %.0f с" % (time.time() - t0))
