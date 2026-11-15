"""W1-A: голова ln C = ln(cfg8·𝓜_CK(θ_CK)) + θ_A·ỹ под процедурой R (карточка, разд. «Формула», «Обучение»); форма CKZ `z_model` с одним признаком.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код `r_*`, `cm_*`, `z_model` не правится (импорт `cm_model.forward / bounds / _x0 / penalty`, `r_loss.rho / ln_f`, `z_model.std_stats / ztil / ztil_raw`).
Публичное API:
- `NP` = 7 (6 C-K + θ_A); `AB` = (−3; 3) — границы θ_A; `std_stats`, `ztil`, `ztil_raw` — из `z_model` (μ, σ по T, ddof 0; обрезка ±3 после стандартизации).
- `lnc_head(v, V, zt)`: ln C = log(c8·𝓜_CK(v[:6])) + zt·v[6] (θ_A прибавляется ПОСЛЕ логарифма: при zt ≡ 0 и v[6] = 0 — путь `r_loss.lnc_of` побитно).
- `loss_a(v, V, zt, lam, c, m)`: mean ρ_κ(ln(RV/(m·F))), κ = c/m, ln F = `r_loss.ln_f` (π, β·g замороженные); штраф λ·‖v‖² на весь вектор.
- `fit_head(V, zt, lam, c, m) -> θ`: L-BFGS-B (maxiter 500, ftol 1e-10), старты θ_CK = `cm_model._x0("CK", r)` (r ∈ `r_loss.SEEDS`), θ_A = 0; минимум потери, ничья — меньший r (как `r_loss.fit_r`).
- `predict_lnc(th, V, zt) -> ndarray`. Один признак ⇒ одна голова (пять голов S-Z с одинаковым ỹ совпали бы с головой 0 побитно)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import math

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import z_model as ZM

torch.set_num_threads(1)
NP, AB = CM.NP + 1, (-3.0, 3.0)
std_stats, ztil, ztil_raw = ZM.std_stats, ZM.ztil, ZM.ztil_raw


def lnc_head(v, V, zt):
    v = torch.as_tensor(v, dtype=torch.float64)
    if v.shape[0] != NP:
        raise ValueError("lnc_head: длина θ %d ≠ %d" % (v.shape[0], NP))
    return torch.log(V.c8 * CM.forward(v[:CM.NP], V, "CK")["M"]) + torch.as_tensor(np.asarray(zt, float), dtype=torch.float64) * v[CM.NP]


def loss_a(v, V, zt, lam: float, c: float, m: float):
    u = torch.log(V.rv) - RL.ln_f(lnc_head(v, V, zt), V)
    return RL.rho(u - math.log(m), c / m).mean() + CM.penalty(torch.as_tensor(v), lam)


def starts(seeds=RL.SEEDS) -> list:
    return [np.concatenate([CM._x0("CK", r), np.zeros(1)]) for r in seeds]


def bounds() -> list:
    return CM.bounds("CK") + [AB]


def fit_head(V, zt, lam: float, c: float, m: float, seeds=RL.SEEDS, maxiter: int = 500) -> np.ndarray:
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss_a(v, V, zt, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    runs = [minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds(), options=dict(maxiter=maxiter, ftol=1e-10)) for x0 in starts(seeds)]
    return runs[int(np.argmin([r.fun for r in runs]))].x


def predict_lnc(th, V, zt) -> np.ndarray:
    return lnc_head(torch.as_tensor(th), V, zt).numpy()
