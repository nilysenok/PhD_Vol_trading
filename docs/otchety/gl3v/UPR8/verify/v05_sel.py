"""VUPR: (1) выбранные входы по якорям — мои против меты автора (JSON рядов UPR8), честные против мутанта «важность по всей выборке»;
(2) мутации в процессе (monkeypatch, файлы не правятся) кода АВТОРА: подмена `gbm.sel_rows` на всю выборку, блок ES в обучение, граница по году — ловят ли утверждения автора."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

U = V.R + "/UPR8"
for CELL, h, group, depth, hpk, fixed, cap, k, cid in (("XG5", 5, "F7", 1, "h0", None, 200, 5, "I5"), ("XG1", 1, "ALL", 4, "json", 120, 764, 120, "I120")):
    ctx = V.xgb_ctx(h)
    cols = V.xgb_cols(ctx, h, group)
    hp = V.xgb_hp(h, hpk, depth)
    for s in V.SEEDS:
        info, infm = [], []
        V.xgb_series(ctx, cols, hp, s, fixed, cap, 1, k, None, info=info)
        V.xgb_series(ctx, cols, hp, s, fixed, cap, 1, k, "imp_all", info=infm)
        theirs = json.load(open(f"{U}/UPR8.{CELL}.{cid}_dev_s{s}.json"))["models"]
        same = all(a["sel"] == b["cols"] and a["trees"] == b["trees"] for a, b in zip(info, theirs))
        diff_mut = [a["A"] for a, b in zip(info, infm) if a["sel"] != b["sel"]]
        print(CELL, "зерно", s, "входы и число деревьев по якорям: моё == автора:", same, "| якоря, где «важность по всей выборке» меняет выбор:", diff_mut)
        if s == 42:
            names = [ctx.cols[i] for i in cols]
            print("   якорь 2017 (мои): ", [names[i] for i in info[0]["sel"]][:8], "| якорь 2021:", [names[i] for i in info[-1]["sel"]][:8])
            if CELL == "XG5":
                print("   отброшены (якорь 2017 / 2021):", [n for i, n in enumerate(names) if i not in info[0]["sel"]], [n for i, n in enumerate(names) if i not in info[-1]["sel"]])

# ---- мутации кода автора в процессе (без правки файлов)
from models_v2.gl3v.upr8 import gbm
from models_v2.gl3v.t2s5 import calc as xc

ctx = xc.make_ctx(5)
cfg = gbm.XCfg(5, "F7", 1, 200, None, 1, "h0", (42,), topk=5)


def attempt(label):
    try:
        gbm.xgb_series(ctx, cfg, 42, (2018,))
        print("  ", label, "-> НЕ поймано (утверждение не сработало)")
    except AssertionError as e:
        print("  ", label, "-> поймано AssertionError:", str(e)[:70])


print("мутации кода автора (monkeypatch):")
orig_sel, orig_stage = gbm.sel_rows, gbm.stage_rows
t, valid = ctx.target("abs")
gbm.sel_rows = lambda c, v, A, f: (np.flatnonzero(valid & (ctx.year <= 2021)), np.flatnonzero((ctx.year == 2021) & valid))
attempt("важность по всей выборке (sel_rows = все пары ≤ 2021)")
gbm.sel_rows = orig_sel


orig_block = ctx.block  # подмена источника строк (контекст), а не функции с утверждениями
ctx.block = lambda b, v: (np.union1d(*orig_block(b, v)), orig_block(b, v)[1])
attempt("блок ES в обучении (№ 99): ctx.block отдаёт обучение ∪ блок")
ctx.block = lambda b, v: (np.flatnonzero((ctx.year <= b - 1) & v), np.flatnonzero((ctx.year == b) & (ctx.tp <= np.datetime64(f"{b}-12-31")) & v))
attempt("граница по году даты вместо t⁺ (№ 228): ctx.block по году")
ctx.block = orig_block
# HAR-J без скачка (Ж-323)
from models_v2.gl3v.upr8 import harj
try:
    harj.forecast(harj.panel("dev"), harj.HSpec(22, "w_m", "fe", 0, False, "share22", False), "dev")
    print("   HAR-J без скачка -> НЕ поймано")
except harj.JumpRefused as e:
    print("   HAR-J без скачка -> поймано JumpRefused:", e)
