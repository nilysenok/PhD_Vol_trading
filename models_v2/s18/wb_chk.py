"""W1-B — проверки до счёта (`docs/otchety/harj_struct/W1/B/CARD.md` разд. 10; Ж-274 п. 6). Только чтение: печать; промежуточное — нет; sha охраняемого до и после `--all`.
- `--dates`: sha256 списка t⁺ и пар «d,t_plus» окна M = константам плана (`w1_eval_cfg`); d, t_plus, rv окна M = `rck.parquet` побитно.
- `--feat`: `cm_feat.build()` (C_sessions с проверкой sha) = `feat.parquet` по c_m, c_w, sc на датах D_M побитно; z конечен.
- `--ident`: взвешенный квантиль при w ≡ 1 = `np.quantile` linear (≤ 1e-14 отн.); `loss_w` при w ≡ 1/n = `r_loss.loss_r` по значению и градиенту (≤ 1e-12 отн.) на синтетической цели (мир 0); подгонка `fit_w` при w ≡ 1 и `fit_r` — max |Δθ| ≤ 1e-6.
- `--weights`: на 24 запросах реальных пулов — отсортированные веса sim = perm = rec побитно; perm детерминирован; rec не убывает по t⁺; запрос в T — отказ; веса не зависят от z вне T ∪ {q}; число w > 0 ≤ k.
- `--nest`: вид unif по всем месяцам через `wb_walk` = `rck.parquet` побитно (`r_walk.assemble`; вложение w ≡ 1 = S-RCK; печатаются только равенство и max отн. |ΔF|).
- `--pit`: цель — синтетика мира 0; месяцы: sim — 2, perm — 1, rec — 1 (случайно, seed 0); порча feat и Y после D ⇒ λ*, w, G не меняются; порча feat после конца месяца и Y пар t⁺ > D ⇒ не меняется ничего (λ*, w, G, c, m, θ, C, neff, age).
- `--syn [--procs k]`: допуск `wb_syn.admission` (мир A ≥ 6 из 8).
- `--iso`: `w1_guard.team_scan("B")` пуст. `--out`: после счёта — ряды `W1/B/*.parquet`: 2198 строк, d, t_plus, rv = rck побитно, F > 0 и конечен.
- `--all [--procs k]`: dates, feat, ident, weights, nest, pit, syn, iso (+ out, если ряды есть); rc 0 только при пустом списке нарушений и неизменных охраняемых sha.
Запуск: python3 -W ignore -m models_v2.s18.wb_chk --all --procs 3 (через `w1_queue`)."""
from __future__ import annotations

import copy
import hashlib
import math
import sys

import numpy as np
import pandas as pd
import torch

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk_chk as CWC
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import w1_eval_cfg as EC
from models_v2.s18 import w1_guard as _G
from models_v2.s18 import wb_core as K
from models_v2.s18 import wb_syn as S
from models_v2.s18 import wb_walk as WW

torch.set_num_threads(1)
RCK = WW.ROOT / "data/regen/harj_struct/R/rck.parquet"
GUARD = [RCK, WW.ROOT / "data/regen/harj_struct/CM/feat.parquet", WW.ROOT / "data/regen/harj_struct/C/C_sessions.parquet", RL.W5G] + list(_G.FILES)   # + общий реестр и ключи (пути — из w1_guard)


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _snap() -> dict:
    s = {str(p): _sha(p) for p in GUARD}
    s["W1/B"] = sorted(p.name for p in WW.OUT_DIR.glob("*")) if WW.OUT_DIR.exists() else []
    return s


def c_dates() -> list:
    x, r = WW.base()["x"], pd.read_parquet(RCK)
    t, p = EC.dates_sha(x["d"], x["t_plus"])
    ok = (t, p) == (EC.T_SHA, EC.P_SHA) and all(np.array_equal(x[k].to_numpy(), r[k].to_numpy()) for k in ("d", "t_plus", "rv"))
    print("dates: sha t⁺ %s…, пар %s…; d, t_plus, rv = rck побитно: %s" % (t[:12], p[:12], ok))
    return [] if ok else ["даты или цель окна M ≠ плану / rck"]


def c_feat() -> list:
    b, f = WW.base(), CF.build()
    i = f.index.get_indexer(pd.DatetimeIndex(b["x"]["d"]))
    ok = all(np.array_equal(f[k].to_numpy(float)[i], b["feat"][k].to_numpy(float)[i]) for k in ("c_m", "c_w", "sc")) and np.isfinite(b["Z"]).all()
    print("feat: build() = feat.parquet по c_m, c_w, sc на D_M побитно, z конечен: %s" % ok)
    return [] if ok else ["feat.parquet ≠ build() или z нефинитен"]


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def c_ident() -> list:
    bad, g = [], np.random.default_rng(0)
    for n in (5, 252, 1567, 2192):
        x = g.lognormal(0.0, 0.6, n)
        e = abs(K.wquant(x, np.ones(n), RL.Q) / np.quantile(x, RL.Q) - 1.0)
        bad += ["wquant n=%d: %.1e" % (n, e)] * (e > 1e-14)
    ctx = S.syn_ctx(S.world("0", 0))
    P = RL.pool_of(K.ARCH, ctx.D, ctx.x, W.month_bounds(ctx)[-1][0])
    V, c, m = ctx.view_train(P), *RL.clip_stats(ctx.x0_train, P)
    wn = torch.full((len(P),), 1.0 / len(P), dtype=torch.float64)
    for s in range(3):
        v1 = torch.as_tensor(g.normal(0.0, 0.3, 6)).requires_grad_(True)
        v2 = v1.detach().clone().requires_grad_(True)
        f1, f2 = K.loss_w(v1, V, 1e-2, c, m, wn), RL.loss_r(v2, V, K.ARCH, 1e-2, c, m, "R")
        f1.backward(), f2.backward()
        e1, e2 = abs(float(f1) / float(f2) - 1.0), _rel(v1.grad.numpy(), v2.grad.numpy())
        bad += ["loss_w ≠ loss_r: %.1e / %.1e" % (e1, e2)] * (max(e1, e2) > 1e-12)
    dth = float(np.max(np.abs(K.fit_w(V, 1e-2, c, m, wn) - RL.fit_r(V, K.ARCH, 1e-2, c, m, "R")[0])))
    bad += ["fit_w(w ≡ 1) ≠ fit_r: %.1e" % dth] * (dth > 1e-6)
    print("ident: квантиль, потеря и градиент при w ≡ 1 = боевым; max |Δθ| fit_w/fit_r = %.1e; нарушений %d" % (dth, len(bad)))
    return bad


def c_weights(n_q: int = 24) -> list:
    b, bad, g = WW.base(), [], np.random.default_rng(1)
    ctx, Z, tp = b["ctx"], b["Z"], np.asarray(b["x"]["t_plus"], "datetime64[ns]")
    mb = [(a, e) for a, e in W.month_bounds(ctx) if len(RL.pool_of(K.ARCH, ctx.D, ctx.x, a)) >= W.MIN_POOL]
    for t in range(n_q):
        a, e = mb[int(g.integers(len(mb)))]
        P = RL.pool_of(K.ARCH, ctx.D, ctx.x, a)
        T, q = (P, int(g.integers(a, e))) if t % 2 else (W.blocks(P)[t % 3][0], int(W.blocks(P)[t % 3][1][int(g.integers(126))]))
        ws = {k: K.weights(k, Z, T, q, (a, 1, q)) for k in ("sim", "perm", "rec")}
        k_ = math.ceil(K.ALPHA * len(T))
        ok = all(np.array_equal(np.sort(ws["sim"]), np.sort(ws[k])) for k in ("perm", "rec"))
        ok = ok and np.array_equal(ws["perm"], K.weights("perm", Z, T, q, (a, 1, q))) and (np.diff(ws["rec"]) >= 0).all() and (tp[T][1:] > tp[T][:-1]).all()
        ok = ok and int((ws["sim"] > 0).sum()) <= k_ and ws["sim"].sum() > 0
        Z2 = Z.copy()
        out = np.setdiff1d(np.arange(len(Z)), np.append(T, q))
        Z2[out] = g.normal(0.0, 50.0, (len(out), 3))
        ok = ok and np.array_equal(K.sim_weights(Z2, T, q), ws["sim"])
        try:
            K.sim_weights(Z, np.append(T, q), q)
            ok = False
        except ValueError:
            pass
        bad += ["веса: запрос %d, месяц %d" % (q, a)] * (not ok)
    print("weights: %d запросов; мультимножества равны, perm детерминирован, rec по t⁺, k, PIT весов, отказ q ∈ T; нарушений %d" % (n_q, len(bad)))
    return bad


def c_nest() -> list:
    ctx = WW.ctx_with()
    df, r = W.assemble("rck", ctx, WW.walk("unif", ctx)), pd.read_parquet(RCK)
    same = W._same(df, r)
    e = _rel(df["F"], r["F"])
    print("nest: unif через wb_walk = rck.parquet побитно: %s; max отн. |ΔF| = %.1e" % (same, e))
    return [] if same else ["вложение w ≡ 1 ≠ S-RCK (max %.1e)" % e]


def _spoiled_ctx(Y, after, seed, y_after) -> tuple:
    b = WW.base()
    feat = CF.build(tab=CWC._spoil(CF.load_c(), after, seed))
    D2 = CM.build_data(b["x"], feat)
    tp = pd.DatetimeIndex(b["x"]["t_plus"])
    D2.rv = np.where(np.asarray(tp > y_after), np.asarray(Y) * 7.0, np.asarray(Y))
    return WW.ctx_with(copy.copy(D2)), K.state_of(b["x"], feat)


def c_pit() -> list:
    b, bad, g = WW.base(), [], np.random.default_rng(0)
    Y = S.world("0", 0)
    ctx, Z, xd, c8 = S.syn_ctx(Y), b["Z"], pd.DatetimeIndex(b["x"]["d"]), b["x"]["C"].to_numpy(float)
    act = [(a, e) for a, e in W.month_bounds(ctx) if len(RL.pool_of(K.ARCH, ctx.D, ctx.x, a)) >= W.MIN_POOL and e < len(xd)]
    picks = list(zip(("sim", "sim", "perm", "rec"), g.choice(len(act), 4, replace=False)))
    for kind, k in picks:
        a, e = act[int(k)]
        D0, dl = xd[a], xd[e - 1]
        (ca, za), (cb, zb) = _spoiled_ctx(Y, D0, 2, D0), _spoiled_ctx(Y, dl, 3, D0)
        res = [WW.fit_month_b(c, z, RL.pool_of(K.ARCH, c.D, c.x, a), c.dp[a:e], c8[a:e], kind, a) for c, z in ((ctx, Z), (ca, za), (cb, zb))]
        eq = lambda r, keys: all(np.array_equal(np.asarray(res[0][q]), np.asarray(r[q]), equal_nan=True) for q in keys)
        ok_a, ok_b = eq(res[1], ("lam", "w", "G")), eq(res[2], ("lam", "w", "G", "c", "m", "theta", "C", "neff", "age"))
        print("pit %s месяц D = %s: порча > D — выбор не изменился: %s; порча > конца месяца и Y t⁺ > D — ничего не изменилось: %s" % (kind, D0.date(), ok_a, ok_b))
        bad += ["PIT %s %s" % (kind, D0.date())] * (not (ok_a and ok_b))
    return bad


def c_syn(procs: int) -> list:
    ok, _ = S.admission(procs)
    return [] if ok else ["синтетика: допуск мира A не пройден"]


def c_iso() -> list:
    from models_v2.s18 import w1_guard
    bad = w1_guard.team_scan("B")
    print("iso: скан w1_guard для wb_*: %s" % ("ok" if not bad else "; ".join(bad)))
    return bad


def c_out() -> list:
    r, bad = pd.read_parquet(RCK), []
    for p in sorted(WW.OUT_DIR.glob("*.parquet")):
        df = pd.read_parquet(p)
        ok = len(df) == 2198 and all(np.array_equal(df[k].to_numpy(), r[k].to_numpy()) for k in ("d", "t_plus", "rv"))
        ok = ok and bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all())
        print("out %s: 2198 строк, d, t_plus, rv = rck, F > 0 и конечен: %s" % (p.name, ok))
        bad += ["выход %s" % p.name] * (not ok)
    return bad


def main(argv) -> int:
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 1
    steps = {"--dates": c_dates, "--feat": c_feat, "--ident": c_ident, "--weights": c_weights, "--nest": c_nest, "--pit": c_pit, "--syn": lambda: c_syn(procs), "--iso": c_iso, "--out": c_out}
    run = [k for k in steps if k != "--out"] + (["--out"] if WW.OUT_DIR.exists() and any(WW.OUT_DIR.glob("*.parquet")) else []) if "--all" in argv else [k for k in steps if k in argv]
    if not run:
        print("укажите --all или " + " | ".join(steps))
        return 2
    s0, bad = _snap(), []
    for k in run:
        bad += steps[k]()
    if _snap() != s0:
        bad.append("охраняемые файлы или W1/B изменились во время проверки")
    print("wb_chk %s: %s" % (" ".join(run), "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
