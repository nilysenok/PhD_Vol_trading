"""W2-I: голова ln C = ln(cfg8·𝓜_CK(θ_CK)) + Σ_j θ_j·Z_j под процедурой R (карточка, разд. «Гибрид», «Признаки и варианты»).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Обобщение `wa_model` на k столбцов; `wa_model`, `cm_model`, `r_loss` не правятся (импорт).
- `lnc_head(v, V, Z)`: log(c8·𝓜_CK(v[:6])) + Z[:, 0]·v[6] + Z[:, 1]·v[7] + … — сложение циклом: при k = 1 путь побитно = `wa_model.lnc_head`.
- `loss_i(v, V, Z, lam, c, m)`: mean ρ_κ(ln(RV/(m·F))), κ = c/m, ln F = `r_loss.ln_f`; штраф λ‖v‖² (`cm_model.penalty`) на весь вектор.
- `fit_head(V, Z, lam, c, m) -> dict(theta, best, funs, xs)`: L-BFGS-B (maxiter 500, ftol 1e-10), старты θ_CK = `cm_model._x0("CK", r)`, r ∈ `r_loss.SEEDS`, новые θ = 0; границы C-K + [−3; 3]; итог — минимум потери, ничья — меньший r (как `wa_model.fit_head`, правило объявлено до счёта).
- `predict_lnc(th, V, Z)`; `zero_cols(th, k, idx)` — копия θ с нулями в новых параметрах idx (абляция «при фиксированных»)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import math

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import wa_model as WM

torch.set_num_threads(1)
AB = WM.AB


def lnc_head(v, V, Z):
    v = torch.as_tensor(v, dtype=torch.float64)
    Z = np.asarray(Z, float)
    if Z.ndim != 2 or v.shape[0] != CM.NP + Z.shape[1]:
        raise ValueError("lnc_head: длина θ %d ≠ 6 + %s" % (v.shape[0], Z.shape))
    out = torch.log(V.c8 * CM.forward(v[:CM.NP], V, "CK")["M"])
    for j in range(Z.shape[1]):
        out = out + torch.as_tensor(np.ascontiguousarray(Z[:, j]), dtype=torch.float64) * v[CM.NP + j]
    return out


def loss_i(v, V, Z, lam: float, c: float, m: float):
    u = torch.log(V.rv) - RL.ln_f(lnc_head(v, V, Z), V)
    return RL.rho(u - math.log(m), c / m).mean() + CM.penalty(torch.as_tensor(v), lam)


def starts(k: int, seeds=RL.SEEDS) -> list:
    return [np.concatenate([CM._x0("CK", r), np.zeros(k)]) for r in seeds]


def bounds(k: int) -> list:
    return CM.bounds("CK") + [AB] * k


def fit_head(V, Z, lam: float, c: float, m: float, seeds=RL.SEEDS, maxiter: int = 500) -> dict:
    k = np.asarray(Z).shape[1]

    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss_i(v, V, Z, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    runs = [minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds(k), options=dict(maxiter=maxiter, ftol=1e-10)) for x0 in starts(k, seeds)]
    funs = np.array([r.fun for r in runs])
    b = int(np.argmin(funs))
    return dict(theta=runs[b].x, best=b, funs=funs, xs=np.array([r.x for r in runs]))


def predict_lnc(th, V, Z) -> np.ndarray:
    return lnc_head(torch.as_tensor(th), V, Z).numpy()


def zero_cols(th, idx) -> np.ndarray:
    t = np.asarray(th, float).copy()
    for j in idx:
        t[CM.NP + j] = 0.0
    return t
