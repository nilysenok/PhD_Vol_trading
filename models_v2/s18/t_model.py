"""S-T-WALK (Ж-262; `S_T_SPEC.md`, разд. 4–5): компонент N1.6 — лаговая передача рыночного фактора внутри канала C поверх замороженного S-RCK. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Только расчёт; код `r_loss`, `cm_model` импортируется без правок. Параметры S-RCK θ_R(d_j) — из `rck.parquet` (заморожены, не обучаются).
Публичное API:
- `FORMS = ("T", "T0", "DT")`; `NP` = {T: 2, T0: 1, DT: 2}; `SEEDS` = (0..4); `bounds(form)` — δ ∈ [−1; 1], θ (DT) ∈ [−3; 3].
- `SRC` — ряд → (форма, колонка ŝ_L, колонка z_L в `feat_t.parquet`); `features(var, feat, d) -> (sL, zL)` на датах d: нефинитный ŝ_L → 0 (компонент выключен), z_L := 0 при ŝ_L = 0 (число таких ячеек печатает вызывающий).
- `frozen_parts(x, rck, D) -> (M_R, η_p)`: 𝓜_R и η_p из θ_R(d_j) каждой пары (`cm_model.forward`, вариант "CK"; η_p — формулой forward).
- `TData(rv, c8, mr, ep, cr, sl, zl).view(sel)`; `lnc_of(v, V, form)`: T: ln(cfg8·[𝓜_R + ŝ_L(expm1(η_p + δ0 + δ1 z_L) − expm1(η_p))]); T0: δ1 = 0 (ŝ_L := s̄_L); DT: ln C_R + θ0 ŝ_L + θ1 z_L.
- `loss(v, V, form, lam, c, m)` — арифметика `r_loss.loss_r` (ρ_κ, `ln_f`, штраф λ‖v‖²); `fit(V, form, lam, c, m, seeds) -> [θ]`: L-BFGS-B (maxiter 500, ftol 1e-10), seed 0 — нули, seeds 1–4 — N(0; 0,05²) с обрезкой, минимум потери, ничья — меньший seed; `predict_lnc(thetas, V, form)`."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
FORMS, NP, SEEDS, SEED_SD = ("T", "T0", "DT"), {"T": 2, "T0": 1, "DT": 2}, RL.SEEDS, 0.05
SRC = {"rckt": ("T", "sL", "zL"), "rcktp": ("T", "sL_p", "zL_p"), "rckts": ("T", "sL_s", "zL_s"), "rckt0": ("T0", "sL_bar", None), "rcdt": ("DT", "sL", "zL")}
FIELDS = ("rv", "c8", "mr", "ep", "cr", "sl", "zl")


def bounds(form: str) -> list:
    return [(-3.0, 3.0) if form == "DT" else (-1.0, 1.0)] * NP[form]


def features(var: str, feat: pd.DataFrame, d) -> tuple:
    _, a, b = SRC[var]
    i = feat.index.get_indexer(pd.DatetimeIndex(d))
    if (i < 0).any():
        raise SystemExit("дата пары не на сетке сессий признаков T")
    sl = feat[a].to_numpy(float)[i]
    sl = np.where(np.isfinite(sl), sl, 0.0)
    zl = np.zeros(len(sl)) if b is None else feat[b].to_numpy(float)[i]
    return sl, np.where(np.isfinite(zl) & (sl > 0), zl, 0.0)


def frozen_parts(x: pd.DataFrame, rck: pd.DataFrame, D) -> tuple:
    th = rck[list(CM.NAMES["CK"])].to_numpy(float)
    mr, ep = np.empty(len(x)), np.empty(len(x))
    for t in np.unique(th, axis=0):
        sel = np.flatnonzero((th == t).all(axis=1))
        V, v = D.view(sel), torch.as_tensor(t)
        mr[sel] = CM.forward(v, V, "CK")["M"].numpy()
        ep[sel] = (v[1] * V.xp + v[3] + v[5] * V.zp).numpy()
    return mr, ep


class TData:
    def __init__(self, **kw):
        for k in FIELDS:
            setattr(self, k, np.asarray(kw[k], float))
            if not np.isfinite(getattr(self, k)).all():
                raise SystemExit("нефинитный вход %s" % k)
        self.n = len(self.rv)

    def view(self, sel) -> "TView":
        return TView(self, sel)


class TView:
    def __init__(self, D: TData, sel):
        self.sel = np.asarray(sel)
        for k in FIELDS:
            setattr(self, k, torch.as_tensor(getattr(D, k)[self.sel]))


def lnc_of(v, V: TView, form: str):
    if form == "DT":
        return torch.log(V.cr) + v[0] * V.sl + v[1] * V.zl
    dl = v[0] + (v[1] * V.zl if form == "T" else 0.0)
    return torch.log(V.c8 * (V.mr + V.sl * (torch.expm1(V.ep + dl) - torch.expm1(V.ep))))


def loss(v, V: TView, form: str, lam: float, c: float, m: float):
    u = torch.log(V.rv) - RL.ln_f(lnc_of(v, V, form), V)
    return RL.rho(u - math.log(m), c / m).mean() + lam * (v ** 2).sum()


def _x0(form: str, seed: int) -> np.ndarray:
    if not seed:
        return np.zeros(NP[form])
    b = np.array(bounds(form))
    return np.clip(np.random.default_rng(seed).normal(0.0, SEED_SD, NP[form]), b[:, 0], b[:, 1])


def fit(V: TView, form: str, lam: float, c: float, m: float, seeds=SEEDS, maxiter: int = 500) -> list:
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss(v, V, form, lam, c, m)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    runs = [minimize(fun, _x0(form, s), jac=True, method="L-BFGS-B", bounds=bounds(form), options=dict(maxiter=maxiter, ftol=1e-10)) for s in seeds]
    return [runs[int(np.argmin([r.fun for r in runs]))].x]


def predict_lnc(thetas, V: TView, form: str) -> np.ndarray:
    return np.mean([lnc_of(torch.as_tensor(t), V, form).numpy() for t in thetas], axis=0)
