"""S-B10-IMPL-1 (Ж-260), тестировщик: синтетика и детекторы для `b10_model`. Детектор возвращает список замечаний: на честном коде пуст, на мутанте — нет. Без сети, боевых данных и записи.
Эталон считается независимо от `b10_model`: numpy-формулы разд. 1.3–1.4 спецификации и `cm_model.forward`."""
from __future__ import annotations

import copy
import math

import torch  # noqa: I001  (первым, потоки torch)

import numpy as np
from scipy.special import expit, logit

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_loss_syn as SY

torch.set_num_threads(1)
Z6 = np.zeros(6)
KINDS_B = ("joint", "pi")


def syn(n: int = 1200, seed: int = 0, th=Z6, b=(0.0, 0.0), sig: float = 0.5, jump: float = 0.01, p_e: float = 0.3, dlnb: float = 1.0):
    """D, lv (π = π^base), s. π^base меняется по дням, ln B ≠ ln cfg8 (иначе b не определено); RV = F*(θ*, b*)·Z, E Z = 1."""
    D, _ = SY.synth_data(n, seed, Z6)
    rng = np.random.default_rng(5000 + seed)
    pi = np.clip(0.5 + 0.2 * rng.normal(size=n), 0.05, 0.95)
    lv = RL.Lv(pi, np.log(D.c8) + dlnb * rng.normal(size=n), 0.02 * rng.normal(size=n), np.ones(n))
    s = (rng.random(n) < p_e).astype(int)
    D2 = copy.copy(D)
    Z = np.exp(sig * rng.normal(size=n) - sig ** 2 / 2) * np.where(rng.random(n) < jump, 30.0, 1.0) / (1.0 + 29.0 * jump)
    D2.rv = np.exp(lnf_ref(th, b, D, lv, s, np.arange(n))) * Z
    return D2, lv, s


def lnc_ref(th, D, sel, c0=None):
    """ln C: ln(c0·𝓜_CK(θ)); c0 по умолчанию cfg8 = D.c8. θ = None — C = C⁰."""
    sel = np.asarray(sel)
    base = np.log((D.c8 if c0 is None else np.asarray(c0, float))[sel])
    if th is None:
        return base
    V = D.view(sel)
    return base + np.log(CM.forward(torch.as_tensor(np.asarray(th, float)), V, "CK")["M"].numpy())


def lnf_ref(th, b, D, lv, s, sel, c0=None):
    sel, b = np.asarray(sel), np.asarray(b, float)
    pi = expit(logit(lv.pi[sel]) + b[np.asarray(s, int)[sel]])
    return (1.0 - pi) * lv.lnb[sel] + pi * lnc_ref(th, D, sel, c0) + lv.bg[sel]


def rho_ref(u, kappa):
    lk = math.log(kappa)
    return np.where(u <= lk, np.exp(np.minimum(u, lk)) - u - 1.0, (kappa - 1.0 - lk) + (kappa - 1.0) * (u - lk))


def x0_of(D, lv, s, c0=None):
    n = len(lv.pi)
    return D.rv / np.exp(lnf_ref(Z6, (0.0, 0.0), D, lv, s, np.arange(n), c0))


def mk_view(BM, D, lv, s, sel=None, c0=None):
    sel = np.arange(len(lv.pi)) if sel is None else sel
    return BM.view(D, lv, sel, s, c0)


def split_v(v, kind):
    v = np.asarray(v, float)
    return (v[:6], v[6:]) if kind == "joint" else (None, v)


def rand_v(kind: str, seed: int = 1, bmax: float = 0.8) -> np.ndarray:
    lo, hi = np.array(CM.bounds("CK")).T
    th = np.clip(np.random.default_rng(seed).normal(0.0, 0.4, 6), lo, hi)
    b = np.clip(np.random.default_rng(100 + seed).normal(0.0, 0.6, 2), -bmax, bmax)
    return np.concatenate([th, b]) if kind == "joint" else b


def lnf_problems(BM) -> list:
    D, lv, s = syn(400, 3)
    V, n, bad = mk_view(BM, D, lv, s), 400, []
    for k in range(3):
        v = rand_v("joint", k + 1)
        th, b = v[:6], v[6:]
        got = BM.ln_f(torch.as_tensor(th), torch.as_tensor(b), V, "joint").numpy()
        bad += ["ln_f joint ≠ эталон (k=%d)" % k] * (not np.allclose(got, lnf_ref(th, b, D, lv, s, np.arange(n)), rtol=1e-12, atol=1e-13))
        got = BM.ln_f(None, torch.as_tensor(b), V, "pi").numpy()
        bad += ["ln_f pi ≠ эталон (k=%d)" % k] * (not np.allclose(got, lnf_ref(None, b, D, lv, s, np.arange(n)), rtol=1e-12, atol=1e-13))
    for k in range(5):      # b = 0: без ветки, расхождение с путём r_loss ≤ 1e-15 (разд. 1.3)
        th = torch.as_tensor(rand_v("joint", 10 + k)[:6])
        a = BM.ln_f(th, torch.zeros(2, dtype=torch.float64), V, "joint")
        r = RL.ln_f(RL.lnc_of(th, V, "CK"), V)
        bad += ["ln_f(θ, 0) − r_loss.ln_f = %.2e > 1e-15" % float((a - r).abs().max())] * (float((a - r).abs().max()) > 1e-15)
    th = torch.as_tensor(rand_v("joint", 7)[:6])
    bad += ["ln_f c ≠ RL.ln_f побитно"] * (not torch.equal(BM.ln_f(th, None, V, "c"), RL.ln_f(RL.lnc_of(th, V, "CK"), V)))
    D2, lv2, s2 = syn(400, 4)      # b чужого состояния: b только у состояния 1 — дни состояния 0 не двигаются
    V2 = mk_view(BM, D2, lv2, s2)
    f0 = BM.ln_f(torch.zeros(6, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), V2, "joint").numpy()
    f1 = BM.ln_f(torch.zeros(6, dtype=torch.float64), torch.tensor([0.0, 1.5], dtype=torch.float64), V2, "joint").numpy()
    bad += ["b_1 двигает дни состояния 0 или не двигает дни состояния 1"] * (not (np.allclose(f0[s2 == 0], f1[s2 == 0], atol=1e-13) and (np.abs(f0[s2 == 1] - f1[s2 == 1]) > 1e-4).any()))
    return bad


def loss_problems(BM) -> list:
    """Известный ответ L = mean ρ_κ(ln RV − ln F − ln m) + λ(‖θ‖² + Σ(ω_s b_s)²) (R) и обычная QLIKE (plain); штраф b — с ω."""
    D, lv, s = syn(500, 5, th=np.array([0.1, 0.2, 0.05, -0.05, 0.1, 0.0]), b=(-0.4, 0.4))
    V, n, bad = mk_view(BM, D, lv, s), 500, []
    om, lam = (0.7, 1.9), 0.05
    c, m = RL.clip_stats(x0_of(D, lv, s), np.arange(n))
    for kind in KINDS_B:
        v = rand_v(kind, 3, 1.5)
        th, b = split_v(v, kind)
        u = np.log(D.rv) - lnf_ref(th, b, D, lv, s, np.arange(n))
        pen = lam * ((0.0 if th is None else float((th ** 2).sum())) + float(((np.asarray(om) * b) ** 2).sum()))
        for mode, want in (("R", rho_ref(u - math.log(m), c / m).mean() + pen), ("plain", (np.exp(u) - u - 1.0).mean() + pen)):
            got = float(BM.loss(torch.as_tensor(v), V, kind, lam, c, m, mode, om))
            bad += ["loss %s/%s: %.12g ≠ эталон %.12g" % (kind, mode, got, want)] * (abs(got - want) > 1e-12 * max(1.0, abs(want)))
    for mode in ("R", "plain"):      # вид c — побитно RL.loss_r
        th = torch.as_tensor(rand_v("joint", 4)[:6])
        bad += ["loss c/%s ≠ RL.loss_r побитно" % mode] * (not torch.equal(BM.loss(th, V, "c", lam, c, m, mode), RL.loss_r(th, V, "CK", lam, c, m, mode)))
    return bad


def _fd(BM, v, V, kind, lam, c, m, mode, om, h=1e-6):
    g = np.zeros(len(v))
    for i in range(len(v)):
        e = np.zeros(len(v))
        e[i] = h
        f = lambda x: float(BM.loss(torch.as_tensor(x), V, kind, lam, c, m, mode, om))
        g[i] = (f(v + e) - f(v - e)) / (2 * h)
    return g


def grad_problems(BM, kind: str) -> list:
    """autograd против центральных разностей: v = 0; точки с парами u > ln κ (κ = 1,05); b на границе ±3; оба режима."""
    D, lv, s = syn(300, 6, th=np.array([0.0, 0.0, 0.2, 0.1, 0.0, 0.0]), b=(-0.5, 0.5), jump=0.05)
    V, bad, om = mk_view(BM, D, lv, s), [], (0.04, 0.05)
    x0 = x0_of(D, lv, s)
    c, m = RL.clip_stats(x0, np.arange(300))
    pts = [("v=0", np.zeros(8 if kind == "joint" else 2), c, m), ("хвост", rand_v(kind, 2), 1.05 * m, m), ("хвост2", rand_v(kind, 3), 1.2 * m, m)]
    edge = rand_v(kind, 4)
    edge[-2:] = (3.0, -3.0)
    pts.append(("b=±3", edge, c, m))
    for name, v, cc, mm in pts:
        for mode in ("R", "plain"):
            vt = torch.as_tensor(v).clone().requires_grad_(True)
            BM.loss(vt, V, kind, 0.1, cc, mm, mode, om).backward()
            g, fd = vt.grad.numpy(), _fd(BM, v, V, kind, 0.1, cc, mm, mode, om)
            bad += ["%s %s/%s: |∇ − FD| = %.2e" % (kind, name, mode, np.abs(g - fd).max())] * (np.abs(g - fd).max() > 1e-6 * max(1.0, np.abs(fd).max()))
    return bad


def grad_b_at_zero_problems(BM, kind: str) -> list:
    """Известный ответ ∂L/∂b_s в b = 0 (plain, λ = 0): mean_j[(1 − RV e^{−ln F})·π(1−π)(ln C − ln B)·1[s_j = s]] ≠ 0 (ветки в потере нет)."""
    D, lv, s = syn(400, 8, th=Z6, b=(-0.5, 0.5))
    V, n = mk_view(BM, D, lv, s), 400
    v = np.zeros(8 if kind == "joint" else 2)
    th, b = split_v(v, kind)
    lnf = lnf_ref(th, b, D, lv, s, np.arange(n))
    act = lv.pi * (1.0 - lv.pi) * (lnc_ref(th, D, np.arange(n)) - lv.lnb) * (1.0 - D.rv * np.exp(-lnf))
    want = np.array([act[s == k].sum() / n for k in (0, 1)])
    vt = torch.as_tensor(v).clone().requires_grad_(True)
    BM.loss(vt, V, kind, 0.0, math.inf, 1.0, "plain", (1.0, 1.0)).backward()
    got = vt.grad.numpy()[-2:]
    bad = ["∂L/∂b в нуле: %s ≠ эталон %s" % (got, want)] * (not np.allclose(got, want, rtol=1e-9, atol=1e-14))
    return bad + ["∂L/∂b в нуле равен 0 (ветка в потере?)"] * bool(np.abs(got).max() < 1e-6)


def omega_problems(BM) -> list:
    D, lv, s = syn(600, 9)
    c0 = D.c8 * np.exp(0.3 + 0.1 * np.random.default_rng(1).normal(size=600))      # C⁰ вида ≠ cfg8
    bad, T = [], np.sort(np.random.default_rng(2).choice(600, 250, replace=False))
    for name, cc in (("cfg8", None), ("c0", c0)):
        V = mk_view(BM, D, lv, s, c0=cc)
        base = D.c8 if cc is None else cc
        for TT in (T, None):
            idx = np.arange(600) if TT is None else TT
            pi, ss = lv.pi[idx], s[idx]
            act = pi * (1 - pi) * (np.log(base[idx]) - lv.lnb[idx])
            want = tuple(math.sqrt(np.mean(act[ss == k] ** 2)) / math.sqrt(np.mean(pi ** 2)) for k in (0, 1))
            got = BM.omega(V, TT)
            bad += ["omega(%s, T=%s) = %s ≠ %s" % (name, "all" if TT is None else "T", got, want)] * (not np.allclose(got, want, rtol=1e-12))
    V = mk_view(BM, D, lv, s)          # PIT: строки вне T не влияют
    D2, lv2 = copy.copy(D), RL.Lv(lv.pi.copy(), lv.lnb.copy(), lv.bg, lv.has)
    out = np.setdiff1d(np.arange(600), T)
    lv2.pi[out], lv2.lnb[out] = 0.5, 3.0
    s2 = s.copy()
    s2[out] = 1 - s2[out]
    bad += ["omega зависит от строк вне T (не PIT)"] * (not np.allclose(BM.omega(V, T), BM.omega(mk_view(BM, D2, lv2, s2), T), rtol=0, atol=0))
    s3 = np.zeros(600, int)           # нет пар состояния 1 ⇒ ω_1 = 0
    w = BM.omega(mk_view(BM, D, lv, s3), None)
    bad += ["пустое состояние: ω_1 = %s ≠ 0" % (w[1],)] * (w[1] != 0.0 or w[0] <= 0)
    return bad


def view_problems(BM) -> list:
    D, lv, s = syn(300, 11)
    sel = np.array([5, 7, 100, 299, 42])
    c0 = D.c8 * 1.7
    V, bad = BM.view(D, lv, sel, s, c0), []
    bad += ["V.s ≠ s_j (состояние дня d_j)"] * (not np.array_equal(V.s.numpy(), s[sel]))
    bad += ["V.lg ≠ logit π^base_j"] * (not np.array_equal(V.lg.numpy(), logit(lv.pi)[sel]))
    bad += ["V.l_pi ≠ π^base_j"] * (not np.array_equal(V.l_pi.numpy(), lv.pi[sel]))
    bad += ["V.c0 ≠ c0_j"] * (not np.array_equal(V.c0.numpy(), c0[sel]))
    bad += ["V.c0 по умолчанию ≠ cfg8"] * (not np.array_equal(BM.view(D, lv, sel, s).c0.numpy(), D.c8[sel]))
    return bad


def c0_problems(BM) -> list:
    """Вид pi при C⁰ = c0 (у S-B10S — rck.C): ln F(0, 0) и ω считаются по c0, а не по cfg8 (известный ответ)."""
    D, lv, s = syn(300, 12)
    c0 = D.c8 * np.exp(0.4)
    V, n = mk_view(BM, D, lv, s, c0=c0), 300
    got = BM.ln_f(None, torch.zeros(2, dtype=torch.float64), V, "pi").numpy()
    bad = ["ln F(0, 0) вида pi не по c0"] * (not np.allclose(got, lnf_ref(None, (0, 0), D, lv, s, np.arange(n), c0), rtol=1e-12, atol=1e-13))
    b = (0.5, -0.5)
    got = BM.ln_f(None, torch.as_tensor(np.array(b)), V, "pi").numpy()
    bad += ["ln F(b) вида pi не по c0"] * (not np.allclose(got, lnf_ref(None, b, D, lv, s, np.arange(n), c0), rtol=1e-12, atol=1e-13))
    bad += ["ω не по c0"] * (np.allclose(BM.omega(V), BM.omega(mk_view(BM, D, lv, s)), rtol=1e-6))
    return bad


def starts_problems(BM) -> list:
    bad = []
    for kind in BM.KINDS:
        st, bnd = BM.starts(kind, (0, 1, 2, 3, 4)), BM.bounds(kind)
        for r, x0 in enumerate(st):
            th0 = CM._x0("CK", r)
            b0 = np.zeros(2) if r == 0 else np.clip(np.random.default_rng(1000 + r).normal(0.0, 0.5, 2), -3.0, 3.0)
            want = {"joint": np.concatenate([th0, b0]), "pi": b0, "c": th0}[kind]
            bad += ["starts %s r=%d ≠ эталон" % (kind, r)] * (not np.array_equal(x0, want))
        lo, hi = np.array(bnd).T
        bad += ["границы %s" % kind] * (not (len(bnd) == len(st[0]) and all((x >= lo).all() and (x <= hi).all() for x in st)))
    bad += ["границы θ ≠ CM.bounds"] * (BM.bounds("joint")[:6] != CM.bounds("CK") or BM.bounds("c") != CM.bounds("CK"))
    bad += ["границы b ≠ ±3"] * (BM.bounds("pi") != [(-3.0, 3.0)] * 2 or BM.bounds("joint")[6:] != [(-3.0, 3.0)] * 2)
    return bad


def level_score_problems(BM, kind: str) -> list:
    """Балл уровня при (θ, b) = 0 в режиме R равен 0 (≤ 1e-12): c, m по x⁰ = RV/F(0, 0) собственного состояния."""
    D, lv, s = syn(500, 13, th=np.array([0, 0, 0.1, 0.1, 0, 0.0]), b=(-0.3, 0.3))
    V, n = mk_view(BM, D, lv, s), 500
    c, m = RL.clip_stats(x0_of(D, lv, s), np.arange(n))
    sh = torch.zeros((), dtype=torch.float64, requires_grad=True)
    BM.loss(torch.zeros(8 if kind == "joint" else 2, dtype=torch.float64), V, kind, 0.0, c, m, "R", (1.0, 1.0), sh).backward()
    return ["балл уровня при 0 = %.2e" % float(sh.grad)] * (abs(float(sh.grad)) > 1e-12)


