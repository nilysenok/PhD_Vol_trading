"""Проверки S-B10-IMPL-1: --check-nest (M.G1), --check-grad (M.G2), --check-pit (M.G3), --synth (M.G4). Только чтение: ничего не пишется, ряды Б10 не считаются."""
from __future__ import annotations

import torch  # noqa: I001  (первым: класс № 152)

import copy, hashlib, math  # noqa: E401

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w3_core as C
from models_v2.s16.x1_ya_walk import month_starts
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import z_walk_syn as ZS

ROOT, DT, NP, S, H = C.ROOT, torch.float64, CM.NP, "models_v2/s18/", "data/regen/harj_"
SHA = dict(t.split("=") for t in (  # разд. 10.1 таблица sha входов (первые 16 знаков)
    S + "r_loss.py=3ae5c9b1af7e38e4 " + S + "r_walk.py=9021113db1d3a0bb " + S + "r_walk_ctx.py=8262991b3bdf70f5 " + S + "cm_model.py=a3f8d71d553e4aeb " + S + "cm_walk.py=96d0a3bf002cbc01 " + S + "cm_layers.py=1d8e0b7e498eeb10 "
    + S + "cm_feat.py=093be85e40a9cd68 " + S + "rd_model.py=686593e94d915cda " + S + "rd_walk.py=ce95e76b159f5e42 " + S + "a_eval_stat.py=74fb64773aafeb27 " + S + "a_eval_spa.py=b941131469704d0c "
    "models_v2/s15/de_e1_state.py=62f2cb540ca98e44 models_v2/s16/x1_w5_gap.py=1e3bafdb0e0354f2 models_v2/s16/x1_w3_core.py=44b80cc5a13c7cbc models_v2/s16/x1_ya_walk.py=3d9f87b51272d712 models_v2/s11/v4_ntp_state.py=d8cd710655a573f7 "
    + H + "struct/R/rck.parquet=97d6fff21834f09e " + H + "struct/RD/rcd.parquet=88b6b8e2e25fc3dc " + H + "struct/RD/ckf.parquet=a980d86d8edd71d3 " + H + "struct/CM/feat.parquet=e31691e0d0dfff1f " + H + "x1/W5/w5g.parquet=0ae40e1bcc7691e1 "
    + H + "deep/E1/x1.parquet=56d9351607780959 " + H + "struct/L/rl1.parquet=28bddc1668d50f6c " + H + "struct/Z/rckz.parquet=e8284586b668126e data/fwd/models/new/x1.parquet=12c2b3614fd2a63b").split())
FIRST_ACTIVE, _W = pd.Timestamp("2020-08-03"), {}


def world() -> dict:
    if not _W:
        x, gap, D = CW.inputs("CK")
        lay0 = BL.layers(x, x["C"], gap, 0.0)
        _W.update(x=x, gap=gap, D=D, n=len(x), lay0=lay0, lv=BL.state(lay0, gap), s=x["s"].to_numpy(int), c8=x["C"].to_numpy(float), feat=CF.load_feat())
        _W["act"] = [a for a in month_starts(x["d"]) if x["d"].iloc[a] >= FIRST_ACTIVE]    # 75 активных месяцев
    return _W


def same(a, b) -> bool:
    return np.array_equal(*(np.asarray(t).view("i8") if np.asarray(t).dtype.kind == "M" else np.asarray(t) for t in (a, b)))


def pool_view(w, a, D=None, lv=None):
    P = RL.pool_of("CK", w["D"], w["x"], a)
    return P, BM.view(w["D"] if D is None else D, w["lv"] if lv is None else lv, P, w["s"])


cm = lambda V, mode="R": BM.stats(V, "joint", mode)    # (ω, c, m) по всем парам V


def check_nest() -> list:
    w, bad = world(), ["sha %s" % p for p, h in SHA.items() if not hashlib.sha256((ROOT / p).read_bytes()).hexdigest().startswith(h)]
    x, gap, n = w["x"], w["gap"], w["n"]
    rck, rcd = (pd.read_parquet(ROOT / "data/regen/harj_struct" / f)["C"].to_numpy(float) for f in ("R/rck.parquet", "RD/rcd.parquet"))
    for nm, c in (("cfg8", w["c8"]), ("rck.C", rck), ("rcd.C", rcd)):
        a, r = BL.layers(x, c, gap, 0.0), CL.layers(x, c, gap)
        ok = all(same(a[k], r[j]) for k, j in (("X1", "X1_V"), ("pi", "pi"), ("pi_base", "pi"), ("F", "F"), ("beta_gap", "beta_gap"), ("refit_date", "refit_date")))
        print("Н5 %s: слои Б10 при b ≡ 0 = cm_layers побитно: %s" % (nm, ok))
        bad += [] if ok else ["Н5 %s" % nm]
    lb, pi = BL.layers(x, w["c8"], gap, np.array([0.7, -1.2])), w["lay0"]["pi_base"].to_numpy()
    ok = same(lb["pi_base"], pi) and not same(lb["pi"], lb["pi_base"])
    ok0 = same(BL.calib(pi, w["s"], np.zeros((n, 2))), pi)
    print("Н7: π^base не зависит от b (0,7; −1,2), π̃ ≠ π^base: %s; calib(·, 0) = π побитно: %s; expit(logit π) ≠ π на %d датах (ветка нужна)" % (ok, ok0, int((BL.calib(pi, w["s"], np.full((n, 2), 1e-300)) != pi).sum())))
    return bad + ([] if ok else ["Н7"]) + ([] if ok0 else ["calib(·, 0)"]) + check_loss(w)


def check_loss(w) -> list:
    bad, rng, e = [], np.random.default_rng(7), 0.0
    V, z = BM.view(w["D"], w["lv"], np.arange(w["n"]), w["s"]), torch.zeros(2, dtype=DT)
    for _ in range(5):
        th = rng.normal(0.0, 0.2, NP)
        th[:2] = np.clip(np.abs(th[:2]), 0.0, 1.0)
        t = torch.as_tensor(th)
        e = max(e, float((BM.ln_f(t, z, V, "joint") - RL.ln_f(RL.lnc_of(t, V, "CK"), V)).abs().max()))
    print("ln_f(θ, 0, joint) против RL.ln_f(lnc_of): max абс. на 5 θ = %.2e (порог 1e-15)" % e)
    bad += ["ln_f %.2e" % e] * (e > 1e-15)
    for a in (month_starts(w["x"]["d"])[40], month_starts(w["x"]["d"])[90]):
        P, Vp = pool_view(w, a)
        for mode in ("R", "plain"):
            om, c, m = cm(Vp, mode)
            v = torch.as_tensor(rng.normal(0.0, 0.1, NP))
            bad += [] if float(BM.loss(v, Vp, "c", 1e-2, c, m, mode, om)) == float(RL.loss_r(v, Vp, "CK", 1e-2, c, m, mode)) else ["loss c ≠ RL.loss_r (%s)" % mode]
        om, c, m = cm(Vp)
        for kind, n_ in (("joint", NP + 2), ("pi", 2), ("c", NP)):
            s = torch.zeros((), dtype=DT, requires_grad=True)
            BM.loss(torch.zeros(n_, dtype=DT), Vp, kind, 0.0, c, m, "R", om, shift=s).backward()
            print("  балл уровня при (θ, b) = 0, %s, |P| = %d: %.2e (порог 1e-12)" % (kind, len(P), float(s.grad)))
            bad += ["балл уровня %s %.2e" % (kind, float(s.grad))] * (abs(float(s.grad)) > 1e-12)
    return bad


def check_grad() -> list:
    w, bad = world(), []
    P, V = pool_view(w, month_starts(w["x"]["d"])[88])
    om, c, m = cm(V)
    for kind in ("joint", "pi"):
        pts, nhi = [np.zeros(NP * (kind == "joint") + 2)] + BM.starts(kind, (1, 2, 3, 4)), 0
        pts[3][-2:], pts[4][-2:] = (3.0, -3.0), (-3.0, 3.0)
        for x_ in pts:
            f = lambda v: BM.loss(v, V, kind, 1e-2, c, m, "R", om)
            v = torch.as_tensor(x_).clone().requires_grad_(True)
            f(v).backward()
            fd = np.array([(float(f(torch.as_tensor(x_ + h))) - float(f(torch.as_tensor(x_ - h)))) / 2e-6 for h in 1e-6 * np.eye(len(x_))])
            err = float(np.max(np.abs(v.grad.numpy() - fd)) / max(np.max(np.abs(v.grad.numpy())), 1e-8))
            th, b = BM.split(torch.as_tensor(x_), kind)
            hi = int(((torch.log(V.rv) - BM.ln_f(th, b, V, kind) - math.log(m)) > math.log(c / m)).sum())
            nhi += hi > 0
            print("  %s, b = %s: отн. расхождение autograd / разностей %.2e; пар с u > ln κ: %d" % (kind, np.round(x_[-2:], 2), err, hi))
            bad += ["градиент %s %.2e" % (kind, err)] * (err > 1e-6)
        bad += ["%s: < 2 точек с u > ln κ" % kind] * (nhi < 2)
    return bad


def spoil(w, a):
    """Порча того, что месяц D видеть не должен: RV пар с t⁺ > D, feat сессий > D, C и b дней ≥ D."""
    x, D, rng, n = w["x"], w["x"]["d"].iloc[a], np.random.default_rng(a), w["n"]
    xs, fs, cs = x.copy(), w["feat"].copy(), w["c8"].copy()
    xs.loc[x["t_plus"] > D, "rv"] *= 7.0
    cs[a:] *= np.exp(rng.normal(0.0, 0.2, n - a))
    xs["C"] = cs
    fs.loc[fs.index > D, fs.select_dtypes("number").columns] *= 1.7
    b0, b1 = np.tile([0.2, -0.3], (n, 1)), np.tile([0.2, -0.3], (n, 1))
    b1[a:] = rng.normal(0.0, 1.0, (n - a, 2))
    return xs, CM.build_data(xs, fs), cs, b0, b1


def month_stats(w, a, xs, Ds, cs, b, v) -> dict:
    lay = BL.layers(xs, cs, w["gap"], b)
    P, V = pool_view(w, a, Ds, BL.state(lay, w["gap"]))
    om, c, m = cm(V)
    return dict(pi_base=lay["pi_base"].to_numpy()[: a + 1], pi=lay["pi"].to_numpy()[:a], beta=lay["beta_gap"].to_numpy()[: a + 1], om=om, c=c, m=m, L=float(BM.loss(torch.as_tensor(v), V, "joint", 1e-2, c, m, "R", om)))


def check_pit() -> list:
    w, bad, v = world(), [], np.random.default_rng(1).normal(0.0, 0.1, NP + 2)
    for a in sorted(int(i) for i in np.random.default_rng(0).choice(w["act"], 3, replace=False)):
        xs, Ds, cs, b0, b1 = spoil(w, a)
        r0, r1, d = month_stats(w, a, w["x"], w["D"], w["c8"], b0, v), month_stats(w, a, xs, Ds, cs, b1, v), w["x"]["d"].iloc[a].date()
        ok = {k: (same(r0[k], r1[k]) if isinstance(r0[k], np.ndarray) else r0[k] == r1[k]) for k in r0}
        print("  D = %s: %s" % (d, "π^base, π̃, β, ω, c, m, L не изменились" if all(ok.values()) else "ИЗМЕНИЛИСЬ: %s" % [k for k in ok if not ok[k]]))
        bad += ["PIT D = %s: %s" % (d, [k for k in ok if not ok[k]])] * (not all(ok.values()))
        x2 = w["x"].assign(rv=np.where(w["x"]["t_plus"] <= w["x"]["d"].iloc[a], 7.0, 1.0) * w["x"]["rv"])    # контроль чувствительности: порча закрытых пар обязана менять c
        bad += ["контроль чувствительности D = %s" % d] * (month_stats(w, a, x2, CM.build_data(x2, w["feat"]), w["c8"], b0, v)["c"] == r0["c"])
    return bad


def syn_world(w, seed, b=(0.0, 0.0), th=None, noise=True):
    D, V = copy.copy(w["D"]), BM.view(w["D"], w["lv"], np.arange(w["n"]), w["s"])
    lf =BM.ln_f(torch.as_tensor(np.zeros(NP) if th is None else np.asarray(th, float)), torch.as_tensor(np.asarray(b, float)), V, "joint").numpy()
    D.rv = np.exp(lf) * (ZS.noise(w["n"], seed) if noise else 1.0)
    return D


def est(w, D, a, lam, mode) -> np.ndarray:
    P, V = pool_view(w, a, D)
    om, c, m = cm(V, mode)
    return BM.fit_full(V, "joint", lam, c, m, mode, om)[0]


def check_synth() -> list:
    w, bad = world(), []
    act = w["act"]
    mons = [act[i] for i in np.linspace(0, len(act) - 1, 20).astype(int)]
    for mode in ("R", "plain"):
        e = np.array([est(w, syn_world(w, 3, (-0.5, 0.5)), a, 1e-3, mode) for a in mons])
        mb = np.median(e[:, NP:], axis=0)
        err = np.round(np.abs(mb - [-0.5, 0.5]), 3)
        print("(а) b* = (−0,5; +0,5), режим %s: медиана b̂ = %s, |b̂ − b*| = %s (порог 0,15); b̂ на границе: %d из 40" % (mode, np.round(mb, 3), err, int((np.abs(e[:, NP:]) > 2.999).sum())))
        bad += ["(а) %s: %s" % (mode, err)] * (err.max() > 0.15)
    e = np.array([est(w, syn_world(w, 4, th=[0.0, 0.0, -0.05, -0.05, 0.0, 0.0]), a, 1e-3, "R") for a in mons])
    mb, mc = float(np.abs(np.median(e[:, NP:], axis=0)).max()), float(abs(np.median(e[:, 2]) + 0.05))
    print("(б) правда — сдвиг уровня C (−0,05; −0,05), joint: max|b̂| = %.3f (порог 0,2), |θ̂_c0 + 0,05| = %.3f (порог 0,03), медиана θ̂_p0 = %.3f" % (mb, mc, float(np.median(e[:, 3]))))
    bad += ["(б) |b̂| %.3f, |θ̂_c0 + 0,05| %.3f" % (mb, mc)] * (mb > 0.2 or mc > 0.03)
    v0 = est(w, syn_world(w, 0, (-0.5, 0.5), noise=False), act[-1], 0.0, "plain")    # справка: без шума правда находится (код верен); sd при шуме Z — в отчёте
    print("(г) без шума, b* = (−0,5; +0,5), λ = 0: b̂ = %s, max|θ̂| = %.3f (порог 0,02)" % (np.round(v0[NP:], 3), np.abs(v0[:NP]).max()))
    return bad + ["(г) без шума правда не найдена"] * (np.abs(v0[NP:] - [-0.5, 0.5]).max() > 0.02) + synth_null(w, act)


def synth_null(w, act) -> list:
    """(в) QLIKE вне выборки считается в ожидании по шуму: E ℓ(F̂) − E ℓ(F0) = mean[F0/F̂ − 1 + ln(F̂/F0)] (E Z = 1), в % от E ℓ(F0) = −E ln Z; шум теста не вносит случайной погрешности."""
    a, bad, te = act[30], [], np.arange(act[30], min(act[30] + 252, w["n"]))
    V, nu = BM.view(w["D"], w["lv"], te, w["s"]), float(-np.mean(np.log(ZS.noise(400000, 0))))
    l0 = BM.ln_f(torch.zeros(NP, dtype=DT), torch.zeros(2, dtype=DT), V, "joint").numpy()
    for lam in RL.GRID:
        v = [est(w, syn_world(w, sd), a, lam, "R") for sd in range(10)]
        rel = [float(np.mean(np.exp(l0 - lf) - 1.0 + lf - l0)) / nu for lf in (BM.ln_f(torch.as_tensor(u[:NP]), torch.as_tensor(u[NP:]), V, "joint").numpy() for u in v)]
        print("(в) нулевой сигнал, λ = %g: QLIKE вне выборки R − ноль = %+.4f %% (ожидание по шуму, 10 обучающих шумов), доля (θ, b) ≠ 0 = %.2f" % (lam, 100 * np.mean(rel), np.mean([np.abs(u).max() > 1e-6 for u in v])))
        bad += ["(в) λ = %g: %+.4f %%" % (lam, 100 * np.mean(rel))] * (100 * np.mean(rel) > 0.1)
    return bad


def main(args: list) -> int:
    fn = {"--check-nest": check_nest, "--check-grad": check_grad, "--check-pit": check_pit, "--synth": check_synth}
    k = [a for a in args if a in fn] or [""]
    bad = fn.get(k[0], lambda: ["укажите --check-nest, --check-grad, --check-pit или --synth"])()
    print("%s: %s" % (k[0], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
