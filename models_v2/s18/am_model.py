"""S-AM-IMPL (AM-MODEL; `docs/otchety/harj_struct/S_AM_SPEC.md`, разд. 2, 4, 10): архитектура CKQ контроля S-AMX — C-K из S-RCK плюс θ_q·q_d в η_c и η_p.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только расчёт; существующие модули (`cm_model`, `r_loss`) не правятся — импорт. Реальной RV t⁺ модуль не читает.
Публичное API:
- `N_PAR = 7`; `NAMES` = имена C-K + `th_q`; `bounds()`: γ_c, γ_p ∈ [0, 1], прочие (включая θ_q) ∈ [−3, 3]; `SEEDS`, `SEED_SD` — как `cm_model`.
- `forward_q(v7, V, q) -> dict(M, Fc, Fp, Fu)` (torch): η_c = γ_c·ln(Ĥ_c/A_c) + θ_c0 + θ_c1·ln(c_d/c_m) + θ_q·q, η_p — то же для p; 𝓜 = 1 + ŝ_c·expm1(η_c) + ŝ_p·expm1(η_p).
  V — `r_loss.view(D, lv, sel)` (поля `cm_model.View` + уровень π, ln B, βg); q — вектор q_d по парам V (torch или numpy, конечный). При θ_q = 0 прибавляется 0,0: 𝓜 побитно равен 𝓜 у C-K.
- `lnc_q(v7, V, q)` = ln(cfg8·𝓜); `loss_q(v7, V, q, lam, c, m)` = mean ρ_κ(ln(RV/(m·F))) + λ‖θ‖² по 7 параметрам, F = `r_loss.ln_f`, κ = c/m (режим "R").
- `fit_q(V, q, lam, c, m, seeds=SEEDS, maxiter=500) -> θ (7)`: L-BFGS-B (ftol 1e-10), старты: seed 0 — ноль, seeds 1–4 — N(0; 0,05²) (`default_rng(seed).normal(0, 0.05, 7)`, γ обрезаны в [0, 1]; первые 6 чисел = старты `cm_model._x0`); минимум потери по перезапускам, ничья — меньший seed. `ftol`, `gtol` — по умолчанию 1e-10 и 1e-5 (умолчание scipy), как у `r_loss.fit_r`; ужесточаются только проверкой вложения.
- `predict_lnc_q(theta, V, q)` — ln C (numpy).
Запуск: `python3 -W ignore -m models_v2.s18.am_model --check-nest | --check-grad | --check` (только чтение; код — `am_model_chk.py`)."""
from __future__ import annotations

import math
import sys

import torch  # noqa: I001  (первым, потоки 1 — класс № 152)
import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
N_PAR, SEEDS, SEED_SD = 7, CM.SEEDS, CM.SEED_SD
NAMES = tuple(CM.NAMES["CK"]) + ("th_q",)
UNIT = CM.UNIT["CK"]


def bounds() -> list:
    return [(0.0, 1.0) if i in UNIT else (-3.0, 3.0) for i in range(N_PAR)]


def _q(a):
    return torch.as_tensor(a, dtype=torch.float64)


def forward_q(v, V, q) -> dict:
    v, q = _q(v), _q(q)     # float64 (список или float32 не снижают точность)
    Ac, Ap = V.sc * V.c8, V.sp * V.c8
    ec = v[0] * V.xc + v[2] + v[4] * V.zc + v[6] * q
    ep = v[1] * V.xp + v[3] + v[5] * V.zp + v[6] * q
    return dict(M=1.0 + V.sc * torch.expm1(ec) + V.sp * torch.expm1(ep), Fc=Ac * torch.exp(ec), Fp=Ap * torch.exp(ep), Fu=V.su * V.c8)


def lnc_q(v, V, q):
    return torch.log(V.c8 * forward_q(v, V, q)["M"])


def loss_q(v, V, q, lam: float, c: float, m: float):
    u = torch.log(V.rv) - RL.ln_f(lnc_q(v, V, q), V)
    return RL.rho(u - math.log(m), c / m).mean() + lam * (v ** 2).sum()


def _x0(seed: int) -> np.ndarray:
    x = np.zeros(N_PAR)
    if seed:
        x = np.random.default_rng(seed).normal(0.0, SEED_SD, N_PAR)       # по спецификации: 7 чисел; первые 6 = старты C-K
        x[list(UNIT)] = np.clip(x[list(UNIT)], 0.0, 1.0)
    return x


def fit_q(V, q, lam: float, c: float, m: float, seeds=SEEDS, maxiter: int = 500, ftol: float = 1e-10, gtol: float = 1e-5) -> np.ndarray:
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss_q(v, V, q, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    runs = [minimize(fun, _x0(s), jac=True, method="L-BFGS-B", bounds=bounds(), options=dict(maxiter=maxiter, ftol=ftol, gtol=gtol)) for s in seeds]
    return runs[int(np.argmin([r.fun for r in runs]))].x


def predict_lnc_q(theta, V, q) -> np.ndarray:
    return lnc_q(torch.as_tensor(np.asarray(theta, float)), V, q).numpy()


if __name__ == "__main__":
    from models_v2.s18 import am_model_chk
    sys.exit(am_model_chk.main(sys.argv[1:]))
