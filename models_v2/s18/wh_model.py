"""W2-H: модель переходов внутридневного состояния над HAR-J, вспомогательные M10-задачи, потеря R (карточка, разд. «Формула»).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код `r_*`, `cm_*` не правится (импорт `r_loss.rho / ln_f`).
Обозначения: сетка 53 слотов, τ_j = j/52 − ½; v = m·ref/K (ref — K1_{s|s−1} или RV_{s−1}); lv = ln v (0, где бара нет).
- `dyn` θ = (a0, a1, k0, b1, nu, phN, cN, cA): φ_j = 0,999·σ(a0 + a1τ_j), κ_j = k0·e^{b1τ_j}; x = y/(v e^q), u = (ν+1)x/(ν−2+x) − 1 (0, где бара нет), q ← φ_j q + κ_j u; Q = q после слота 52.
- `stat` θ = (nu, b, bA, cN, cA): q̄_j = среднее u_k (x_k = y_k/v_k) по барам ≤ j; без обратной связи, затухания, времени дня, порядка.
- ψ = log1p(Σ_j w_j·expm1(cN + g_j)), w = m/K; g_j = phN·Φ_j·Q (dyn, Φ_j = Π_{i<j} φ_i) или b·Q̄ (stat). θ = 0 ⇒ ψ ≡ 0 точно.
- вспомогательная задача: точки CK, горизонты «час» (6 слотов) и «остаток»; F = Σ_A exp(lv + cA + h), h = Φ_{j+1→j'}·q_{j+1} (dyn) или bA·q̄_j (stat); ℓ = V/F − ln(V/F) − 1 по годным выборкам (все слоты есть, ref конечен, V > 0).
API: `CK`, `HZ` (2, 8, 53), `KINDS` = {"dyn": 8, "stat": 5}; `Batch(st, idx, ref, perm=False)`; `forward(th, B, kind, aux)` -> (ψ, ℓ_aux | None);
`penalty(th, kind, lam)`; `loss(th, B, kind, mu, Vp, pos, lam, c, m)`; `bounds(kind, mu)`; `starts(kind)`; `fit(B, kind, mu, Vp, pos, lam, c, m) -> [(x, fun)]` (все старты); `pick(runs)`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import math

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
S = 53
TAU = torch.arange(S, dtype=torch.float64) / 52.0 - 0.5
CK = (5, 11, 17, 23, 29, 35, 41, 46)
HZ = np.zeros((2, len(CK), S), bool)
for _i, _j in enumerate(CK):
    HZ[0, _i, _j + 1:_j + 7] = True
    HZ[1, _i, _j + 1:] = True
KINDS = {"dyn": 8, "stat": 5}
PHI_MAX = 0.999
I_CA = 7


class Batch:
    """Сессии idx склада; ref ∈ {"k1", "rvp"}; perm — бары дня (y вместе с m) в порядке склада `perm` (w не переставляется)."""

    def __init__(self, st: dict, idx, ref: str = "k1", perm: bool = False):
        idx = np.asarray(idx, int)
        y, pr, m, K = st["y"][idx], st["pr"][idx], st["m"][idx], st["K"][idx].astype(float)
        w = m / K[:, None]
        if perm:
            p = st["perm"][idx]
            y, m = np.take_along_axis(y, p, 1), np.take_along_axis(m, p, 1)
        rf = st[ref][idx]
        self.ok = np.isfinite(rf) & (rf > 0)
        lv = np.where(pr & self.ok[:, None], np.log(np.where(pr, m, 1.0)) + np.log(np.where(self.ok, rf, 1.0) / K)[:, None], 0.0)
        V = np.einsum("hcj,bj->bhc", HZ.astype(float), y)
        full = np.all(~HZ[None] | pr[:, None, None, :], axis=-1)            # (B, 2, 8): все слоты горизонта есть
        self.va = full & self.ok[:, None, None] & (V > 0)
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.y, self.pr, self.lv, self.w, self.V = t(y), torch.as_tensor(pr), t(lv), t(w), t(V)
        self.mask = torch.as_tensor(HZ)
        self.n = len(idx)


def _u(x, nu):
    return (nu + 1.0) * x / (nu - 2.0 + x) - 1.0


def forward(th, B: Batch, kind: str, aux: bool):
    th = torch.as_tensor(th, dtype=torch.float64)
    if kind == "dyn":
        a0, a1, k0, b1, nu, phN, cN, cA = th
        phi = PHI_MAX * torch.sigmoid(a0 + a1 * TAU)
        kap = k0 * torch.exp(b1 * TAU)
        q, qc = torch.zeros(B.n, dtype=torch.float64), []
        for j in range(S):
            u = torch.where(B.pr[:, j], _u(B.y[:, j] * torch.exp(-B.lv[:, j] - q), nu), torch.zeros_like(q))
            q = phi[j] * q + kap[j] * u
            if j in CK:
                qc.append(q)
        lP = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(torch.log(phi), 0)[:-1]])
        g = phN * torch.exp(lP)[None, :] * q[:, None]
    elif kind == "stat":
        nu, b, bA, cN, cA = th
        u = torch.where(B.pr, _u(B.y * torch.exp(-B.lv), nu), torch.zeros_like(B.y))
        qb = torch.cumsum(u, 1) / torch.clamp(torch.cumsum(B.pr.to(torch.float64), 1), min=1.0)
        g = (b * qb[:, -1])[:, None].expand(-1, S)
    else:
        raise ValueError(kind)
    psi = torch.log1p((B.w * torch.expm1(cN + g)).sum(1))
    if not aux:
        return psi, None
    if kind == "dyn":
        jc = torch.as_tensor([j + 1 for j in CK])                              # состояние после бара j — q_{j+1}; ln Φ_{j+1→j'} = lP_{j'} − lP_{j+1}
        e = torch.clamp(lP[None, :] - lP[jc][:, None], max=0.0)                # (8, 53); слоты до точки — вне горизонта (обрезка только от переполнения)
        h = torch.exp(e)[None] * torch.stack(qc, 1)[:, :, None]                 # (B, 8, 53)
    else:
        h = (bA * qb[:, list(CK)])[:, :, None].expand(-1, -1, S)
    E = torch.exp(B.lv[:, None, :] + cA + h)
    F = torch.stack([(E * B.mask[k][None]).sum(-1) for k in range(2)], 1)     # (B, 2, 8)
    va = torch.as_tensor(B.va)
    r = B.V[va] / F[va]
    return psi, (r - torch.log(r) - 1.0)


def penalty(th, kind: str, lam: float):
    th = torch.as_tensor(th, dtype=torch.float64)
    sel = [2, 1, 3, 5, 6] if kind == "dyn" else [1, 3]
    return lam * (th[sel] ** 2).sum()


def loss(th, B: Batch, kind: str, mu: float, Vp, pos, lam: float, c: float, m: float):
    """Vp — `r_loss.view` пар обучения; pos — позиции их дней d в B; c, m — обрезка и уровень R по тем же парам."""
    psi, la = forward(th, B, kind, aux=mu > 0)
    u = torch.log(Vp.rv) - RL.ln_f(torch.log(Vp.c8) + psi[torch.as_tensor(pos)], Vp)
    f = RL.rho(u - math.log(m), c / m).mean() + penalty(th, kind, lam)
    if mu > 0:
        f = f + mu * la.mean()
    return f


def bounds(kind: str, mu: float) -> list:
    if kind == "dyn":
        return [(-3.0, 8.0), (-5.0, 5.0), (0.0, 0.2), (-2.0, 2.0), (2.5, 20.0), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0) if mu > 0 else (0.0, 0.0)]
    return [(2.5, 20.0), (-3.0, 3.0), (-3.0, 3.0) if mu > 0 else (0.0, 0.0), (-1.0, 1.0), (-1.0, 1.0) if mu > 0 else (0.0, 0.0)]


def starts(kind: str) -> list:
    if kind == "dyn":
        return [np.array([math.log(p / PHI_MAX / (1 - p / PHI_MAX)), 0.0, k, 0.0, 6.0, 0.5, 0.0, 0.0]) for p, k in ((0.9, 0.05), (0.97, 0.02), (0.7, 0.10))]
    return [np.array([6.0, b, b, 0.0, 0.0]) for b in (0.05, 0.02, 0.10)]


def fit(B: Batch, kind: str, mu: float, Vp, pos, lam: float, c: float, m: float, maxiter: int = 500) -> list:
    bnd = bounds(kind, mu)

    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss(v, B, kind, mu, Vp, pos, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    out = []
    for x0 in starts(kind):
        x0 = np.clip(x0, [b[0] for b in bnd], [b[1] for b in bnd])
        r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, ftol=1e-10))
        out.append((r.x, float(r.fun)))
    return out


def pick(runs: list) -> int:
    """Номер старта с минимальной штрафованной потерей обучения; ничья — меньший номер (правило карточки, до счёта)."""
    return int(np.argmin([f for _, f in runs]))


def end_state(th, B: Batch, kind: str) -> np.ndarray:
    """Q (dyn) или Q̄ (stat) на закрытии — для условия L-H (тот же путь, что `forward`)."""
    th = torch.as_tensor(th, dtype=torch.float64)
    with torch.no_grad():
        if kind == "stat":
            u = torch.where(B.pr, _u(B.y * torch.exp(-B.lv), th[0]), torch.zeros_like(B.y))
            return (u.sum(1) / torch.clamp(B.pr.to(torch.float64).sum(1), min=1.0)).numpy()
        a0, a1, k0, b1, nu = th[:5]
        phi, kap = PHI_MAX * torch.sigmoid(a0 + a1 * TAU), k0 * torch.exp(b1 * TAU)
        q = torch.zeros(B.n, dtype=torch.float64)
        for j in range(S):
            u = torch.where(B.pr[:, j], _u(B.y[:, j] * torch.exp(-B.lv[:, j] - q), nu), torch.zeros_like(q))
            q = phi[j] * q + kap[j] * u
        return q.numpy()


def psi_of(th, B: Batch, kind: str) -> np.ndarray:
    with torch.no_grad():
        return forward(th, B, kind, aux=False)[0].numpy()
