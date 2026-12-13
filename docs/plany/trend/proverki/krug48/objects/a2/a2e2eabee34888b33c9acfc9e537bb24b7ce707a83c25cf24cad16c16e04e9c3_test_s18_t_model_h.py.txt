"""S-T-WALK, тестировщик (Ж-262): синтетика и независимые эталоны для `t_model` (S_T_SPEC разд. 4–5, 11.3). Без сети, боевых данных и записи. `import torch` первым (класс № 152)."""
import math

import torch  # noqa: I001

import numpy as np

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_loss_syn as SY
from models_v2.s18 import t_model as TM

torch.set_num_threads(1)
THETA_R = np.array([0.4, 0.5, 0.15, -0.1, 0.3, 0.2])      # γ_c, γ_p, θ_c0, θ_p0, θ_c1, θ_p1 — «выпущенный» θ_R, не ноль


def released_parts(D0, th: np.ndarray) -> tuple:
    """𝓜_R, η_p строки j из θ_R **её** строки (th[j]) — по формулам CK (спец. разд. 4.1), векторно, независимо от `cm_model.forward` и `t_model.frozen_parts`."""
    V = D0.view(np.arange(len(th)))
    xc, xp, zc, zp = (getattr(V, k).numpy() for k in ("xc", "xp", "zc", "zp"))
    ec, ep = th[:, 0] * xc + th[:, 2] + th[:, 4] * zc, th[:, 1] * xp + th[:, 3] + th[:, 5] * zp
    return 1.0 + D0.sc * np.expm1(ec) + D0.sp * np.expm1(ep), ep


def syn(n: int = 1000, seed: int = 0, dl=(0.0, 0.0), form: str = "T", su_sl: float = 0.9, sig: float = 0.4, jump: float = 0.01, pi: float = 0.5, theta_r=THETA_R):
    """Возвращает (TData, lv, D_cm). 𝓜_R, η_p — независимо от `t_model`: прямо из формул `cm_model.forward` для заданного θ_R.
    RV = F(δ*)·Z, E Z = 1; ŝ_L = su_sl·ŝ_p ≤ ŝ_p (спец. разд. 3); z_L ~ N(0; 0,7)."""
    D0, lv = SY.synth_data(n, seed, np.zeros(6), pi=pi, sig=sig, jump=jump)
    D0.c8, D0.Hc, D0.Hp = np.round(D0.c8 * 31.7, 4), D0.Hc * 31.7, D0.Hp * 31.7      # масштаб %² и не-exp значения cfg8, как у боевых: иначе exp(ln c) = c точно и «копия» неотличима от пересчёта
    lv.lnb = lv.lnb + np.log(31.7)
    rng = np.random.default_rng(500 + seed)
    mr, ep = released_parts(D0, np.broadcast_to(np.asarray(theta_r, float), (n, 6)))
    sl, zl = D0.sp * rng.uniform(0.2, su_sl, n), rng.normal(0.0, 0.7, n)
    th = np.broadcast_to(np.asarray(theta_r, float), (n, 6))
    cr = np.where(th.any(axis=1), np.exp(torch.log(torch.as_tensor(D0.c8 * mr)).numpy()), D0.c8)     # как rck.C: θ_R = 0 ⇒ cfg8 копией, иначе exp(ln(cfg8·𝓜_R))
    kw = dict(rv=np.ones(n), c8=D0.c8, mr=mr, ep=ep, cr=cr, sl=sl, zl=zl)
    Dt = TM.TData(**kw)
    Vt = RL.view(Dt, lv, np.arange(n))
    lnf = RL.ln_f(TM.lnc_of(torch.as_tensor(np.asarray(dl, float)), Vt, form), Vt).numpy()
    Z = np.exp(sig * rng.normal(size=n) - sig ** 2 / 2) * np.where(rng.random(n) < jump, 30.0, 1.0) / (1.0 + 29.0 * jump)
    kw["rv"] = np.exp(lnf) * Z
    return TM.TData(**kw), lv, D0


def m_t_ref(D, d0: float, d1: float) -> np.ndarray:
    """Эталон 𝓜_T без `t_model`: тождество спец. разд. 4.1 — ŝ_u + ŝ_c e^{η_c} + (ŝ_p − ŝ_L) e^{η_p} + ŝ_L e^{η_p+δ}; через 𝓜_R и expm1 (определение) — для сверки двух записей."""
    dl = d0 + d1 * D.zl
    return D.mr + D.sl * (np.expm1(D.ep + dl) - np.expm1(D.ep))


def lnc_ref(D, form: str, v) -> np.ndarray:
    v = np.asarray(v, float)
    if form == "DT":
        return np.log(D.cr) + v[0] * D.sl + v[1] * D.zl
    d1 = v[1] if form == "T" else 0.0
    return np.log(D.c8 * m_t_ref(D, v[0], d1))


def grad_problems(form: str, n: int = 600, seed: int = 7) -> list:
    """autograd против центральных разностей (h = 1e-6) ≤ 1e-6 отн.; ≥ 2 точек с парами выше ln κ."""
    D, lv, _ = syn(n, seed, dl=(0.3, 0.2), form="T")
    V, bad, hi = RL.view(D, lv, np.arange(n)), [], 0
    rng, k = np.random.default_rng(seed), TM.NP[form]
    for i in range(5):
        p = rng.uniform(-0.6, 0.6, k) * (3.0 if form == "DT" else 1.0)
        f = lambda v: TM.loss(v, V, form, 1e-2, 1.5, 1.0)
        v = torch.as_tensor(p).clone().requires_grad_(True)
        f(v).backward()
        fd = np.array([(float(f(torch.as_tensor(p + h))) - float(f(torch.as_tensor(p - h)))) / 2e-6 for h in 1e-6 * np.eye(k)])
        g = v.grad.numpy()
        err = float(np.max(np.abs(g - fd)) / max(np.max(np.abs(g)), 1e-8))
        u = (torch.log(V.rv) - RL.ln_f(TM.lnc_of(torch.as_tensor(p), V, form), V)).numpy()
        hi += int((u > math.log(1.5)).any())
        bad += ["градиент %s точка %d: %.2e" % (form, i, err)] * (err > 1e-6)
    return bad + ["точек с парами выше ln κ: %d" % hi] * (hi < 2)
