"""VUPR «попробуй сломать» для XGBoost-клеток (на МОИХ рядах, мутации — флаги моей реализации, основное дерево не затрагивается):
(1) PIT-тест отравления целей: цели пар с t⁺ ≥ 01.01.A заменены случайными множителями — прогнозы годов с якорем ≤ A обязаны не измениться (честный путь) и обязаны измениться у мутанта «важность по всей выборке»;
(2) мутанты: важность по всей выборке (утечка), блок ES в обучении (№ 99), граница по году даты вместо t⁺ (№ 228); (3) одно зерно 42 вместо трёх (№ 221 а)."""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

CELL = sys.argv[1]
SEEDS = V.SEEDS
CFG = {"XG1": dict(h=1, group="ALL", depth=4, hpk="json", fixed=120, cap=764, refit=1, kl="KL1", cand=dict(k=120)),
       "XG5": dict(h=5, group="F7", depth=1, hpk="h0", fixed=None, cap=200, refit=1, kl="KL1", cand=dict(k=5)),
       "XG22": dict(h=22, group="F1", depth=3, hpk="json", fixed=None, cap=51, refit=2, kl="KL0", cand=dict(leaves=6))}[CELL]
h = CFG["h"]
ctx = V.xgb_ctx(h)
cols = V.xgb_cols(ctx, h, CFG["group"])


def run(cand=True, seed=42, mut=None):
    c = CFG["cand"] if cand else {}
    hp = V.xgb_hp(h, CFG["hpk"], CFG["depth"], c.get("leaves"))
    return V.xgb_series(ctx, cols, hp, seed, CFG["fixed"], CFG["cap"], CFG["refit"], c.get("k"), mut)


def anchor_of(Y):
    return 2017 + ((Y - 2017) // CFG["refit"]) * CFG["refit"]


def poison_test(mut):
    """Для каждого якоря A: отравить цели пар с t⁺ ≥ 01.01.A; прогнозы лет с якорем ≤ A не должны измениться. Возвращает число нарушений по якорям."""
    ref = run(True, 42, mut)
    ref["y"] = ref["date"].dt.year
    bad = {}
    y0 = ctx.y.copy()
    rng = np.random.default_rng(7)
    for A in sorted({anchor_of(Y) for Y in V.DEV_YEARS}):
        m = ctx.tp >= np.datetime64(f"{A}-01-01")
        ctx.y = y0.copy()
        ctx.y[m] = y0[m] * np.exp(rng.normal(0, 1.0, m.sum()))
        out = run(True, 42, mut)
        ctx.y = y0
        out["y"] = out["date"].dt.year
        ys = [Y for Y in V.DEV_YEARS if anchor_of(Y) <= A]
        a = ref[ref["y"].isin(ys)].reset_index(drop=True)
        b = out[out["y"].isin(ys)].reset_index(drop=True)
        assert (a[["date", "ticker"]].values == b[["date", "ticker"]].values).all()
        bad[A] = int((a["f"].to_numpy() != b["f"].to_numpy()).sum())
    return bad


def eval_series(cs, bs, label):
    Lc, Lb = V.loss_series(cs, h, CFG["kl"]), V.loss_series(bs, h, CFG["kl"])
    L = V.pair(Lc, Lb)
    r, st = V.decide(L, h), V.stability(L)
    print("  %-34s M17 cand %.6f (база %.6f) потеря %+.4f%% p90 %.4f%% (42) %s бумаг %d лет %d кризис %+.2f%%" % (label, r["m17_a"], r["m17_b"], r["loss"], r["p90"], r["ok42"], st["tickers_ok"], st["years_ok"], st["crisis2020"]))
    return r


print("=====", CELL)
print("PIT-тест отравления (число изменившихся прогнозов по якорям; честный путь обязан дать 0):")
print("  честный:", poison_test(None))
if CFG["cand"].get("k"):
    print("  мутант «важность по всей выборке»:", poison_test("imp_all"))
base3 = [run(False, s) for s in SEEDS]
cand3 = [run(True, s) for s in SEEDS]
print("решение (на моих рядах):")
eval_series(cand3, base3, "честный кандидат, 3 зерна")
eval_series([cand3[0]], [base3[0]], "одно зерно 42 (№ 221 а)")
for i, s in enumerate(SEEDS):
    L = V.pair(V.loss_series([cand3[i]], h, CFG["kl"]), V.loss_series([base3[i]], h, CFG["kl"]))
    print("    зерно %d: потеря %+.4f%%" % (s, V.pct(V.m17(L, "a"), V.m17(L, "b"))))
muts = (["imp_all"] if CFG["cand"].get("k") else []) + (["es_in_train"] if CFG["fixed"] is None else []) + ["year_not_tp"]
for mu in muts:
    cm = [run(True, s, mu) for s in SEEDS]
    eval_series(cm, base3, "мутант " + mu)
# граница обучения по t⁺: счёт нарушений у мутанта year_not_tp для якорей (ES-случай)
t = np.log(ctx.y + V.EPS)
valid = np.isfinite(t)
for A in sorted({anchor_of(Y) for Y in V.DEV_YEARS}):
    tr_h, va_h = V.xgb_rows(ctx, valid, A, CFG["fixed"], None)
    tr_m, va_m = V.xgb_rows(ctx, valid, A, CFG["fixed"], "year_not_tp")
    lim = V.end_of(A - 2) if CFG["fixed"] is None else V.end_of(A - 1)
    print("  якорь %d: честное обучение max t⁺ %s (предел %s); мутант year_not_tp: строк с t⁺ > предела %d" % (A, str(ctx.tp[tr_h].max())[:10], str(lim)[:10], int((ctx.tp[tr_m] > lim).sum())))
    if va_h is not None:
        assert np.intersect1d(tr_h, va_h).size == 0
