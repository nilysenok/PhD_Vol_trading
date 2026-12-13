"""Обвязка тестов AM-MODEL (не тест): загрузка am_model (боевой или копия-мутант по AM_MODEL_PATH), синтетика пар с уровнем R.
Только numpy/torch, сети и боевых файлов нет."""
import importlib.util
import os

import numpy as np
import torch

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from s18_cm_synth import make_data

N7 = 7


def load():
    p = os.environ.get("AM_MODEL_PATH")
    if not p:
        from models_v2.s18 import am_model
        return am_model
    spec = importlib.util.spec_from_file_location("am_model_mut", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_view(n=300, seed=0, theta6=None, q_sd=1.0):
    """V — вид r_loss на n парах (cm-Data + π, ln B, β·g); q — ряд активности пар."""
    D = make_data(n, seed=seed, theta=theta6)
    g = np.random.default_rng(seed + 100)
    lv = RL.Lv(g.uniform(0.3, 0.9, n), np.log(D.c8) + 0.1 * g.normal(size=n), np.zeros(n), np.ones(n))
    V = RL.view(D, lv, np.arange(n))
    q = torch.as_tensor(q_sd * g.normal(size=n))
    return D, V, q


def lnc7(am, v, V, q):
    """ln C из forward_q: тензор ln C либо словарь с ключом M (C = cfg8·M)."""
    out = am.forward_q(v, V, q)
    if isinstance(out, dict):
        return torch.log(V.c8 * out["M"])
    return out


def theta7(res):
    """θ (7 чисел) из ответа fit_q: массив, список θ (r_loss-стиль) или словарь с ключом theta."""
    if isinstance(res, dict):
        res = res["theta"]
    a = np.asarray(res, float)
    return a.reshape(-1, N7)[0] if a.ndim > 1 else a


def r_loss_q(am, v, V, q, lam, c, m):
    """Потеря режима R (формула r_loss.loss_r) на lnc7: mean ρ_κ(ln(RV/(m·F))) + λ‖θ‖²."""
    import math
    u = torch.log(V.rv) - RL.ln_f(lnc7(am, v, V, q), V) - math.log(m)
    return RL.rho(u, c / m).mean() + lam * (v ** 2).sum()


def x0_c_m(V, T=None):
    x0 = RL.x0_of(V, "CK")
    T = np.arange(len(x0)) if T is None else T
    c, m = RL.clip_stats(x0, T)
    return c, m


ZERO7 = torch.zeros(N7, dtype=torch.float64)
__all__ = ["load", "make_view", "lnc7", "theta7", "r_loss_q", "x0_c_m", "ZERO7", "CM", "RL"]
