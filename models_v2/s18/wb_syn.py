"""W1-B, синтетика под риск 1 карточки (`docs/otchety/harj_struct/W1/B/CARD.md` разд. 9–10): восстанавливает ли память аналогов зависимость параметров C-K от состояния. Объявлено до счёта, 15.11.2026.
Мир (цель Y — не реальная RV; входы x, D, π, β, z — реальные, PIT): θ*_i = 0, кроме th_c1,i = +B при z1_i ≥ медианы z1 по D_M и −B иначе (мир A, B = 2,0); мир 0 — θ* ≡ 0.
ln F*_i = (1 − π_i)·ln B_mix,i + π_i·ln(cfg8_i·𝓜_K(θ*_i)) + β_i g_i; Y_i = F*_i·exp(σ·ε_i − σ²/2), σ = 0,5, ε ~ N(0, 1), rng = default_rng((20261115, мир, повтор)).
Счёт: последние 6 активных месяцев окна M; на каждом — `wb_walk.fit_month_b` вида sim и unif (вложение S-RCK) над ctx с D.rv = Y; потеря — ℓ(Y, F_fr) на днях этих месяцев (π, β заморожены; слои не пересчитываются: они читают реальную RV).
Допуск (обязателен до счёта на D_M): мир A — sim лучше unif не меньше чем в 6 из 8 повторов. Мир 0 (4 повтора) — диагностика ложного выигрыша, допуском не является.
API: `world(kind, rep) -> Y`; `rep_result(args) -> dict`; `admission(procs=1) -> (ok, rows)`. Только чтение; пишет только печать."""
from __future__ import annotations

import copy

import numpy as np
import torch

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import wb_core as K
from models_v2.s18 import wb_walk as WW

torch.set_num_threads(1)
BETA, SIGMA, N_A, N_0, NEED, N_MONTHS = 2.0, 0.5, 8, 4, 6, 6
WORLDS = {"A": 1, "0": 0}


def world(kind: str, rep: int) -> np.ndarray:
    b = WW.base()
    D, lv, Z = b["D"], b["lv"], b["Z"]
    V = D.view(np.arange(D.n))
    M = {}
    for s in (1.0, -1.0):
        v = torch.zeros(RL.n_par(K.ARCH), dtype=torch.float64)
        v[4] = s * BETA if kind == "A" else 0.0
        M[s] = CM.forward(v, V, "CK")["M"].numpy()
    Mk = np.where(Z[:, 0] >= np.median(Z[:, 0]), M[1.0], M[-1.0])
    lnf = (1.0 - lv.pi) * lv.lnb + lv.pi * np.log(D.c8 * Mk) + lv.bg
    eps = np.random.default_rng((K.SEED, WORLDS[kind], rep)).standard_normal(D.n)
    return np.exp(lnf + SIGMA * eps - 0.5 * SIGMA ** 2)


def syn_ctx(Y) -> W.Ctx:
    b = WW.base()
    D2 = copy.copy(b["D"])
    D2.rv = np.asarray(Y, float)
    return WW.ctx_with(D2)


def months() -> list:
    ctx = WW.ctx_with()
    return W.month_bounds(ctx)[-N_MONTHS:]


def rep_result(args) -> dict:
    kind, rep = args
    Y = world(kind, rep)
    ctx, Z, c8 = syn_ctx(Y), WW.base()["Z"], WW.base()["x"]["C"].to_numpy(float)
    lv, loss = WW.base()["lv"], {}
    for k in ("sim", "unif"):
        ls = []
        for a, b in months():
            r = WW.fit_month_b(ctx, Z, RL.pool_of(K.ARCH, ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b], k, a)
            lnf = (1.0 - lv.pi[a:b]) * lv.lnb[a:b] + lv.pi[a:b] * np.log(r["C"]) + lv.bg[a:b]
            ls.append(RL.ell(Y[a:b], lnf))
        loss[k] = float(np.concatenate(ls).mean())
    return dict(world=kind, rep=rep, sim=loss["sim"], unif=loss["unif"], d_pct=100.0 * (loss["sim"] - loss["unif"]) / loss["unif"])


def admission(procs: int = 1) -> tuple:
    tasks = [("A", r) for r in range(N_A)] + [("0", r) for r in range(N_0)]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(procs) as pool:
            rows = pool.map(rep_result, tasks)
    else:
        rows = [rep_result(t) for t in tasks]
    wins = sum(r["sim"] < r["unif"] for r in rows if r["world"] == "A")
    for r in rows:
        print("SYN мир %s повтор %d: ℓ sim %.6f, unif %.6f, Δ %+.3f %%" % (r["world"], r["rep"], r["sim"], r["unif"], r["d_pct"]))
    print("SYN допуск: мир A — sim лучше unif в %d из %d (нужно ≥ %d); мир 0 — побед %d из %d (диагностика)" % (
        wins, N_A, NEED, sum(r["sim"] < r["unif"] for r in rows if r["world"] == "0"), N_0))
    return wins >= NEED, rows
