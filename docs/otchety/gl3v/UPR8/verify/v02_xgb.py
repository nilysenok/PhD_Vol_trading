"""VUPR XGBoost: свой цикл якорей (vlib.xgb_series); база и кандидат по трём зёрнам; сверка с рядами автора/баз; решение (42), устойчивость, сложность.
Запуск: python3 v02_xgb.py XG1|XG5|XG22"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

R, U = V.R, V.R + "/UPR8"
CELL = sys.argv[1]
SEEDS = V.SEEDS
CFG = {
    "XG1": dict(h=1, group="ALL", depth=1 and 4, hpk="json", fixed=120, cap=764, refit=1, kl="KL1", cand=dict(k=120), cid="I120",
                base=[f"{R}/T2/T2S5.D4_h1_dev_s{s}.parquet" for s in SEEDS], exact=None),
    "XG5": dict(h=5, group="F7", depth=1, hpk="h0", fixed=None, cap=200, refit=1, kl="KL1", cand=dict(k=5), cid="I5",
                base=[f"{R}/T2/T2S5.K2_h5_dev_s{s}.parquet" for s in SEEDS], exact=[f"{R}/U/T2S2/D1_h5_s{s}.parquet" for s in SEEDS]),
    "XG22": dict(h=22, group="F1", depth=3, hpk="json", fixed=None, cap=51, refit=2, kl="KL0", cand=dict(leaves=6), cid="L6",
                 base=[f"{R}/U/T2S4/D3_h22_s{s}.parquet" for s in SEEDS], exact=None),
}[CELL]
h = CFG["h"]
t0 = time.time()
ctx = V.xgb_ctx(h)
cols = V.xgb_cols(ctx, h, CFG["group"])
print(CELL, "ctx", ctx.n, "входов группы", len(cols), "%.0f с" % (time.time() - t0))


def run(cand: bool, seed: int, mut=None, info=None):
    c = CFG["cand"] if cand else {}
    hp = V.xgb_hp(h, CFG["hpk"], CFG["depth"], c.get("leaves"))
    return V.xgb_series(ctx, cols, hp, seed, CFG["fixed"], CFG["cap"], CFG["refit"], c.get("k"), mut, info=info)


base_m, cand_m, cinfo = [], [], {}
for s in SEEDS:
    t1 = time.time()
    base_m.append(run(False, s))
    inf = []
    cand_m.append(run(True, s, info=inf))
    cinfo[s] = inf
    print(" зерно", s, "%.0f с" % (time.time() - t1))
# сверка с рядами автора
cand_a = [V.read_pq(f"{U}/UPR8.{CELL}.{CFG['cid']}_dev_s{s}.parquet") for s in SEEDS]
base_a = [V.read_pq(p) for p in CFG["base"]]
for s, m, a in zip(SEEDS, cand_m, cand_a):
    print(" кандидат s%d: моя vs автор:" % s, V.cmp_frames(V.with_tp(m, h), a))
for s, m, a in zip(SEEDS, base_m, base_a):
    print(" база s%d: моя vs файл базы:" % s, V.cmp_frames(V.with_tp(m, h), a))
# оценка: на МОИХ рядах и (для сверки) на рядах автора
for tag, cs, bs in (("мои ряды", cand_m, base_m), ("ряды автора", cand_a, base_a)):
    kl = CFG["kl"]
    Lc, Lb = V.loss_series(cs, h, kl), V.loss_series(bs, h, kl)
    L = V.pair(Lc, Lb)
    r, st = V.decide(L, h), V.stability(L)
    print("[%s] M17 база %.6f cand %.6f потеря %.4f%% p90 %.4f%% (42) %s | бумаг %d/17 лет %d/5 кризис2020 %.3f%% | years %s" % (
        tag, r["m17_b"], r["m17_a"], r["loss"], r["p90"], r["ok42"], st["tickers_ok"], st["years_ok"], st["crisis2020"], {k: round(float(v), 3) for k, v in st["y"].items()}))
    if CFG["exact"] and tag == "мои ряды":
        ex = [V.read_pq(p) for p in CFG["exact"]]
        Le = V.loss_series(ex, h, kl)
        L2 = V.pair(Lc, Le)
        r2, st2 = V.decide(L2, h), V.stability(L2)
        print("   против точной: M17 точная %.6f потеря %.4f%% p90 %.4f%% (42) %s | бумаг %d/17 лет %d/5" % (r2["m17_b"], r2["loss"], r2["p90"], r2["ok42"], st2["tickers_ok"], st2["years_ok"]))
        for sd in (1, 2, 3):
            print("   чувствительность p90 (точная) seed %d: %.4f" % (sd, V.boot_upper(L2, h, 2000, sd)["p90"]))
    if tag == "мои ряды":
        for sd in (1, 2, 3):
            print("   чувствительность p90 (база) seed %d: %.4f" % (sd, V.boot_upper(L, h, 2000, sd)["p90"]))
        print("   p90 seed 2811 B=10000: %.4f" % V.boot_upper(L, h, 10000, 2811)["p90"])
# сложность (мои меры из моделей)
ci = [x for s in SEEDS for x in cinfo[s]]
print("сложность кандидата (среднее по моделям): листья %.1f деревья %.1f входы %.1f" % (np.mean([x["leaves"] for x in ci]), np.mean([x["trees"] for x in ci]), np.mean([x["inputs"] for x in ci])))
binf = []
for s in SEEDS:
    run(False, s, info=binf)
print("сложность базы: листья %.1f деревья %.1f входы %.1f" % (np.mean([x["leaves"] for x in binf]), np.mean([x["trees"] for x in binf]), np.mean([x["inputs"] for x in binf])))
json.dump({"cand": cinfo, "base": binf}, open(os.path.join(os.path.dirname(__file__), f"out_{CELL}_info.json"), "w"), default=str)
print("итого %.0f с" % (time.time() - t0))
