"""Проверки S-T-WALK (`t_walk`): --check-nest (W.G1), --check-pit (W.G2), --check-frozen (W.G3), --check (W.G4), --check-grad (W.G5), --synth (W.G6). Только чтение: ничего в `T/` не пишется.
W.G2 и W.G4 требуют рядов `T/*.parquet` и обучения δ на реальной RV — до регистрации отказ («после регистрации»); `check_pit(syn=True)` — прогон кода на синтетической RV.
Признаки: `feat_t.parquet`, а если его нет — синтетика по схеме разд. 3 (печатается)."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым)
import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW

ACT = ("2020-08-03", 75)


def feat() -> pd.DataFrame:
    if TW.FEAT_T.exists():
        return pd.read_parquet(TW.FEAT_T)
    print("признаки: feat_t.parquet нет — СИНТЕТИКА по схеме разд. 3 (sL = ŝ_p·U(0,1; 0,5), zL ~ N(0; 0,7))")
    x, rng = TW.base_inputs()[0], np.random.default_rng(0)
    d = pd.DatetimeIndex(x["d"])
    sp, out = CF.load_feat()["sp"].reindex(d).to_numpy(float), pd.DataFrame(index=d)
    for s in ("", "_p", "_s"):
        out["sL" + s], out["zL" + s] = sp * rng.uniform(0.1, 0.5, len(d)), rng.normal(0.0, 0.7, len(d))
    out["sL_bar"] = sp * 0.3
    return out


def zero_parts(ctx: TW.TCtx, form: str) -> list:
    c0 = ctx.rck["C"].to_numpy(float)
    return [(a, b, TW.fit_month(ctx, form, np.arange(0), ctx.dp[a:b], c0[a:b])) for a, b in RW.month_bounds(ctx)]


def check_nest() -> list:
    x, _, _, rck, _, (mr, _) = TW.base_inputs()
    cr = np.exp(np.mean([torch.log(torch.as_tensor(x["C"].to_numpy(float)) * torch.as_tensor(mr)).numpy()], axis=0))
    on, rc = rck["lam"].to_numpy(float) > 0, rck["C"].to_numpy(float)
    n_all, n_on = int((cr != rc).sum()), int((cr[on] != rc[on]).sum())
    n_off = int((rc[~on] != x["C"].to_numpy(float)[~on]).sum())
    print("Н2: C_R из θ_R (forward, exp ln) ≠ rck.C побитно: %d из %d дат всего (max отн. %.1e); при λ* > 0: %d из %d; при λ* = 0 / до включения rck.C = cfg8 копией: расхождений %d из %d" % (n_all, len(cr), np.max(np.abs(cr / rc - 1.0)), n_on, on.sum(), n_off, (~on).sum()))
    bad, f = ["Н2: %d дат λ* > 0: C_R ≠ rck.C; %d дат λ* = 0: rck.C ≠ cfg8" % (n_on, n_off)] * (n_on > 0 or n_off > 0), feat()
    for var in TW.IDS:
        ctx = TW.make_ctx(var, f)
        df = TW.assemble(var, ctx, zero_parts(ctx, TM.SRC[var][0]))
        r = {k: bool(np.array_equal(df[k].to_numpy(), rck[k2].to_numpy())) for k, k2 in (("C", "C"), ("X1_R", "X1_R"), ("F", "F"))}
        print("Н1 %s: δ ≡ 0 ⇒ C_T, X1_T, F_T = rck.C, rck.X1_R, rck.F побитно: %s" % (var, r))
        bad += ["Н1 %s: %s" % (var, r)] * (not all(r.values()))
    return bad


def _calls_fit_r(path: Path) -> list:
    return [n.lineno for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, (ast.Name, ast.Attribute)) and getattr(n, "attr", getattr(n, "id", "")) in ("fit_r", "loss_r")]


def check_frozen() -> list:
    bad, here, f = [], Path(__file__).parent, feat()
    for n in ("t_model", "t_walk"):
        hit = _calls_fit_r(here / (n + ".py"))
        print("AST %s: обращений к r_loss.fit_r / loss_r: %d" % (n, len(hit)))
        bad += ["%s обращается к fit_r/loss_r" % n] * bool(hit)
    ctx = TW.make_ctx("rckt", f)
    h0, th0 = hashlib.sha256(ctx.rck.to_numpy(float).tobytes()).hexdigest(), ctx.rck[list(CM.NAMES["CK"])].copy()
    df = TW.assemble("rckt", ctx, zero_parts(ctx, "T"))
    same = np.array_equal(df[list(CM.NAMES["CK"])].to_numpy(), th0.to_numpy()) and np.array_equal(pd.read_parquet(TW.RCK)[list(CM.NAMES["CK"])].to_numpy(), th0.to_numpy())
    print("θ_R в выходе = колонкам rck.parquet побитно: %s; rck в памяти не изменён: %s" % (same, h0 == hashlib.sha256(ctx.rck.to_numpy(float).tobytes()).hexdigest()))
    for p in (TW.T_DIR / o for o in TW.OUTS.values() if (TW.T_DIR / o).exists()):
        ok = np.array_equal(pd.read_parquet(p)[list(CM.NAMES["CK"])].to_numpy(), th0.to_numpy())
        print("выход %s: θ_R = rck побитно: %s" % (p.name, ok))
        bad += ["%s: θ_R ≠ rck" % p.name] * (not ok)
    return bad + ["θ_R в выходе ≠ rck"] * (not same)


def check_grad(seed: int = 0) -> list:
    bad, rng, f = [], np.random.default_rng(seed), feat()
    for form, var in (("T", "rckt"), ("T0", "rckt0"), ("DT", "rcdt")):
        ctx = TW.make_ctx(var, f)
        P = RL.pool_of("CK", ctx.D, ctx.x, len(ctx.x) - 1)
        P = P[-900:]
        c, m = RL.clip_stats(ctx.x0, P)
        V, errs, tails = ctx.view(P), [], 0
        for _ in range(5):
            v0 = rng.uniform(-0.4, 0.4, TM.NP[form])
            v = torch.as_tensor(v0).clone().requires_grad_(True)
            TM.loss(v, V, form, 1e-2, c, m).backward()
            g = v.grad.numpy()
            gn = np.array([(TM.loss(torch.as_tensor(v0 + e), V, form, 1e-2, c, m) - TM.loss(torch.as_tensor(v0 - e), V, form, 1e-2, c, m)).item() / 2e-6 for e in np.eye(len(v0)) * 1e-6])
            u = torch.log(V.rv) - RL.ln_f(TM.lnc_of(torch.as_tensor(v0), V, form), V) - np.log(m)
            tails += int((u > np.log(c / m)).any())
            errs.append(float(np.linalg.norm(g - gn) / max(np.linalg.norm(g), 1e-12)))
        print("%s: 5 точек, max отн. |autograd − разности| = %.2e, точек с парами u > ln κ: %d" % (form, max(errs), tails))
        bad += ["%s: градиент %.2e / хвост в %d точках" % (form, max(errs), tails)] * (max(errs) > 1e-6 or tails < 2)
    return bad


def _spoil(ctx: TW.TCtx, D0, a: int, b: int, seed: int) -> tuple:
    """(контекст с RV пар t⁺ > D0; контекст с признаками, θ_R и C_R дат ≥ конца месяца испорченными)."""
    rng, x = np.random.default_rng(seed), ctx.x
    rv = np.where(np.asarray(x["t_plus"], "datetime64[ns]") > np.datetime64(D0), ctx.rv * rng.uniform(0.2, 5.0, len(ctx.rv)), ctx.rv)
    kw, later = {k: getattr(ctx.D, k).copy() for k in TM.FIELDS}, np.arange(len(x)) >= b
    rck2 = ctx.rck.copy()
    rck2.loc[later, list(CM.NAMES["CK"])] = rng.uniform(0.0, 0.5, (int(later.sum()), 6))
    mr, ep = TM.frozen_parts(x, rck2, TW.base_inputs()[2])
    kw["mr"][later], kw["ep"][later], kw["cr"][later] = mr[later], ep[later], kw["cr"][later] * 3.0
    kw["sl"][later], kw["zl"][later] = rng.uniform(0.0, 0.5, int(later.sum())), rng.normal(0.0, 3.0, int(later.sum()))
    ctxB = TW.TCtx(x, ctx.rck, ctx.gap, ctx.lv, TM.TData(**kw))
    return ctx.with_rv(rv), ctxB


def _same(r0: dict, r1: dict, keys) -> bool:
    return all(np.array_equal(np.asarray(r0[k]), np.asarray(r1[k]), equal_nan=True) for k in keys)


def _ref_g(ctx: TW.TCtx, form: str, P) -> np.ndarray:
    """G по блокам, посчитанная независимо от `t_walk.choose` (блоки — `RW.blocks` этого модуля); раскладка как в `fit_month`."""
    G = np.full((3, RW.NB), np.nan)
    if len(P) < TW.MIN_POOL:
        return G
    for i, lam in enumerate(TW.LAMS):
        for j, (T, Vb) in enumerate(RW.blocks(P)):
            c, m, VV = *RL.clip_stats(ctx.x0, T), ctx.view(Vb)
            lnf = RL.ln_f(torch.as_tensor(TM.predict_lnc(TM.fit(ctx.view(T), form, lam, c, m), VV, form)), VV).numpy()
            G[i, j] = float(RL.ell(ctx.rv[Vb], lnf).mean()) - float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
    return G


def check_pit(n_months: int = 3, seed: int = 0, syn: bool = False, vars_=None) -> list:
    if not syn and not TW.T_DIR.joinpath("rckt.parquet").exists():
        raise SystemExit("W.G2 pending: после регистрации и прогона T-RUN (до этого δ на реальной RV не обучается); --syn — прогон кода на синтетике")
    bad, rng, f = [], np.random.default_rng(seed), feat()
    for var in vars_ or TW.IDS:
        ctx0, form = TW.make_ctx(var, f), TM.SRC[var][0]
        if syn:
            ctx0 = ctx0.with_rv(np.exp(ctx0.lnf0) * _noise(len(ctx0.rv), rng))
        mb = [(a, b) for a, b in RW.month_bounds(ctx0) if pd.Timestamp(ctx0.x["d"].iloc[a]) >= pd.Timestamp(ACT[0]) and b < len(ctx0.x)]
        c0 = ctx0.rck["C"].to_numpy(float)
        for k in rng.choice(len(mb), n_months, replace=False):
            a, b = mb[int(k)]
            ca, cb = _spoil(ctx0, ctx0.x["d"].iloc[a], a, b, int(rng.integers(1_000_000)))
            res = [TW.walk_variant(var, c, positions={a})[0][2] for c in (ctx0, ca, cb)]   # боевой путь walk_variant (T-M5, T-M15)
            ref = _ref_g(ctx0, form, RL.pool_of("CK", ctx0.D, ctx0.x, a))   # эталон G: пул и блоки из этого модуля, не из t_walk
            keys = ("lam", "w", "G", "c", "m", "theta", "C", "n_train")
            ok_a = _same(res[0], res[1], keys) and np.array_equal(res[0]["G"], ref, equal_nan=True)
            ok_b = _same(res[0], res[2], keys)
            P = RL.pool_of("CK", ctx0.D, ctx0.x, a)
            T, Vb = RW.blocks(P)[-1]
            cm = RL.clip_stats(ctx0.x0, T)
            rv2 = ctx0.rv.copy()
            rv2[Vb] *= 7.0
            ok_v = all(np.array_equal(TM.fit(ctx0.view(T), form, lam, *cm)[0], TM.fit(ctx0.with_rv(rv2).view(T), form, lam, *cm)[0]) for lam in RL.GRID)
            print("PIT %s месяц D = %s: порча RV пар t⁺ > D: %s; порча признаков/θ_R/C_R после месяца: %s; порча RV пар V_b не меняет δ̂ на T_b: %s; λ* = %s" % (var, ctx0.x["d"].iloc[a].date(), ok_a, ok_b, ok_v, res[0]["lam"]))
            bad += ["PIT %s %s: %s/%s/%s" % (var, ctx0.x["d"].iloc[a].date(), ok_a, ok_b, ok_v)] * (not (ok_a and ok_b and ok_v))
    return bad


def _noise(n: int, rng) -> np.ndarray:
    z = np.exp(0.5 * rng.standard_normal(n) - 0.125)
    z = np.where(rng.random(n) < 0.01, z * 30.0, z)
    return z / z.mean()


def tree(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.parquet"))} if d.is_dir() else {}


def check() -> list:
    h0, bad, x = tree(TW.T_DIR), [], TW.base_inputs()[0]
    for var, out in TW.OUTS.items():
        if not (TW.T_DIR / out).exists():
            bad.append("W.G4 pending: нет %s (после регистрации и прогона T-RUN)" % out)
            continue
        bad += check_file(var, pd.read_parquet(TW.T_DIR / out), x)
    h1 = tree(TW.T_DIR)
    print("sha256 выходов до/после равны: %s (%d файлов)" % (h0 == h1, len(h1)))
    return bad + ([] if h0 == h1 else ["--check изменил выходы"])


def check_file(var: str, df: pd.DataFrame, x) -> list:
    from models_v2.s18.t_walk_fchk import check_file as cf
    return cf(var, df, x)


def synth() -> list:
    from models_v2.s18.t_walk_syn import synth as sy
    return sy()
