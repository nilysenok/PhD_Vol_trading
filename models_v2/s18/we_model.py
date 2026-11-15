"""W1-E-MODEL (Ж-274, команда E; `docs/otchety/harj_struct/W1/E/CARD.md`, разд. 2): компонент общей части C над замороженным S-RCK.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только расчёт; `cm_model`, `r_loss` импортируются без правок; параметры S-RCK θ_R(d_j) — из `rck.parquet` (не обучаются).
Публичное API:
- `NP` = 2 (δ0, δ1); `SEEDS` = (0..4); `bounds()` — δ ∈ [−1; 1]; `FIELDS` = rv, c8, mr (𝓜_R), ec (η_c^R), sc (ŝ_c), zc (ln c_d/c_m), sl (s̃ ряда; 0 — компонент выключен), cr (C_R = rck.C).
- `frozen_parts(x, rck, D) -> (mr, ec)`: 𝓜_R и η_c^R = γ_c·ln(Ĥ_c/A_c) + θ_c0 + θ_c1·z_c из θ_R пары (`cm_model.forward`, "CK"; η_c — формулой forward).
- `lnc_of(v, V)`: ln(cfg8·[𝓜_R + ŝ_c·(expm1(η_c^R + Δ) − expm1(η_c^R))]), Δ = δ0·s̃ + δ1·s̃·z_c. Одна форма у всех трёх рядов: W1-E1 (s̃), W1-E1a (s̃ := 1 на маске), W1-E1b (s̃ контроля поворота).
- `loss(v, V, lam, c, m)` — арифметика `r_loss.loss_r` режима "R" (ρ_κ по ln(RV/(m·F)), `r_loss.ln_f`) + λ‖δ‖²; `fit(V, lam, c, m) -> [θ]`: L-BFGS-B (maxiter 500, ftol 1e-10), seed 0 — нули, 1–4 — N(0; 0,05²) с обрезкой; минимум потери, ничья — меньший seed.
- `predict_lnc(thetas, V)`."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым, потоки = 1)
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
NP, SEEDS, SEED_SD = 2, RL.SEEDS, 0.05
FIELDS = ("rv", "c8", "mr", "ec", "sc", "zc", "sl", "cr")


def bounds() -> list:
    return [(-1.0, 1.0)] * NP


def frozen_parts(x: pd.DataFrame, rck: pd.DataFrame, D) -> tuple:
    th = rck[list(CM.NAMES["CK"])].to_numpy(float)
    mr, ec = np.empty(len(x)), np.empty(len(x))
    for t in np.unique(th, axis=0):
        sel = np.flatnonzero((th == t).all(axis=1))
        V, v = D.view(sel), torch.as_tensor(t)
        mr[sel] = CM.forward(v, V, "CK")["M"].numpy()
        ec[sel] = (v[0] * V.xc + v[2] + v[4] * V.zc).numpy()
    return mr, ec


class WData:
    def __init__(self, **kw):
        for k in FIELDS:
            setattr(self, k, np.asarray(kw[k], float))
            if not np.isfinite(getattr(self, k)).all():
                raise SystemExit("нефинитный вход %s" % k)
        self.n = len(self.rv)

    def view(self, sel) -> "WView":
        return WView(self, sel)


class WView:
    def __init__(self, D: WData, sel):
        self.sel = np.asarray(sel)
        for k in FIELDS:
            setattr(self, k, torch.as_tensor(getattr(D, k)[self.sel]))


def lnc_of(v, V: WView):
    dl = v[0] * V.sl + v[1] * V.sl * V.zc
    return torch.log(V.c8 * (V.mr + V.sc * (torch.expm1(V.ec + dl) - torch.expm1(V.ec))))


def loss(v, V: WView, lam: float, c: float, m: float):
    u = torch.log(V.rv) - RL.ln_f(lnc_of(v, V), V)
    return RL.rho(u - math.log(m), c / m).mean() + lam * (v ** 2).sum()


def _x0(seed: int) -> np.ndarray:
    if not seed:
        return np.zeros(NP)
    b = np.array(bounds())
    return np.clip(np.random.default_rng(seed).normal(0.0, SEED_SD, NP), b[:, 0], b[:, 1])


def fit(V: WView, lam: float, c: float, m: float, seeds=SEEDS, maxiter: int = 500) -> list:
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss(v, V, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    runs = [minimize(fun, _x0(s), jac=True, method="L-BFGS-B", bounds=bounds(), options=dict(maxiter=maxiter, ftol=1e-10)) for s in seeds]
    return [runs[int(np.argmin([r.fun for r in runs]))].x]


def predict_lnc(thetas, V: WView) -> np.ndarray:
    return np.mean([lnc_of(torch.as_tensor(t), V).numpy() for t in thetas], axis=0)
