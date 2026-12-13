"""RR-CORE-T, CT.G1: синтетика с известным ответом (S_RR_SPEC разд. 8, «уровень»); реальные ряды не читаются.
Мир: ln IV — AR(1) φ = 0,95, с. о. инноваций 0,25; F⁰ = E[IV' | прошлое]; истинная поправка уровня a* = −0,04 (IV = IV'·e^{π a*});
RV = IV·e^{ε − ½·0,08}; RR = 1,1·IV·e^{η − ½·0,04}; RR* = ĉ·RR (ĉ — 250 прошлых сессий, `rr_data.chat_of`).
Оценка â — минимум mean ρ_κ(ln(y/(m·F⁰e^{πa}))) по a, ρ — `r_loss.rho`, c, m — `r_loss.clip_stats` по x0 = y/F⁰ (цель обучения); 200 повторов × 1500 пар.
Ожидания: sd(â | RR*) < sd(â | RV), отношение ≈ √(0,1025/0,1425) = 0,85 ∈ [0,71; 0,95]; |mean â(RR*) − mean â(RV)| ≤ 0,01; однородность â(k·y) = â(y).
Сторож: на время счёта чтение parquet, `rr_data.load`, `cm_walk.inputs` — исключение. Модуль `rr_data` — боевой или копия из `RR_MUT_DIR`."""
import ast
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import minimize_scalar

from models_v2.s18 import r_loss as RL

PHI, SNU, S2RV, S2RR, A_STAR, NP, WARM, REPS = 0.95, 0.25, 0.08, 0.04, -0.04, 1500, 250, 200


def _rr_data():
    d = os.environ.get("RR_MUT_DIR")
    if not d or not (Path(d) / "rr_data.py").exists():
        from models_v2.s18 import rr_data
        return rr_data
    spec = importlib.util.spec_from_file_location("rr_data_under_test_syn", Path(d) / "rr_data.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RD = _rr_data()


def gen(seed: int):
    """Полный ряд NP + WARM: (F0, π, RV, RR)."""
    rng, n = np.random.default_rng(seed), NP + WARM
    nu = rng.normal(0, SNU, n)
    prev, ln, f0 = rng.normal(0, SNU / np.sqrt(1 - PHI ** 2)), np.empty(n), np.empty(n)
    for i in range(n):
        f0[i] = np.exp(PHI * prev + 0.5 * SNU ** 2)           # E[IV' | прошлое], IV' = e^{ln}
        prev = ln[i] = PHI * prev + nu[i]
    pi = rng.uniform(0.35, 0.5, n)
    iv = np.exp(ln + pi * A_STAR)                              # истина: F = F⁰·e^{π a*}
    rv = iv * np.exp(rng.normal(0, np.sqrt(S2RV), n) - 0.5 * S2RV)
    rr = 1.1 * iv * np.exp(rng.normal(0, np.sqrt(S2RR), n) - 0.5 * S2RR)
    return f0, pi, rv, rr


def world(seed: int):
    """(F0, π, RV, RR, RR*, ĉ) на последних NP парах."""
    f0, pi, rv, rr = gen(seed)
    ch = RD.chat_of(rv, rr)
    sl = slice(WARM, NP + WARM)
    return f0[sl], pi[sl], rv[sl], rr[sl], (ch * rr)[sl], ch[sl]


def a_hat(f0, pi, y) -> float:
    """Оценка уровня тем же приёмом, что у R: x0 = y/F⁰, c и m по цели, ρ_κ при κ = c/m."""
    c, m = RL.clip_stats(y / f0, np.arange(len(y)))
    ly, lf, p = (torch.as_tensor(np.log(y)), torch.as_tensor(np.log(f0)), torch.as_tensor(pi))
    f = lambda a: float(RL.rho(ly - lf - p * a - math.log(m), c / m).mean())
    return float(minimize_scalar(f, bounds=(-1.0, 1.0), method="bounded", options=dict(xatol=1e-9)).x)


def _boom(*a, **k):
    raise AssertionError("синтетика читает реальные данные")


def _guard(mp):
    from models_v2.s18 import cm_walk
    mp.setattr(pd, "read_parquet", _boom)
    mp.setattr(RD, "load", _boom)
    mp.setattr(cm_walk, "inputs", _boom)


@pytest.fixture
def guard(monkeypatch):
    _guard(monkeypatch)


@pytest.fixture(scope="module")
def estimates():
    mp = pytest.MonkeyPatch()
    _guard(mp)
    try:
        out = np.array([[a_hat(f0, pi, y) for y in (rv, rrs)] for f0, pi, rv, rr, rrs, ch in (world(s) for s in range(REPS))])
    finally:
        mp.undo()
    return out[:, 0], out[:, 1]


def test_world_chat_is_250_prior_sessions_and_about_one_over_1_1():
    f0, pi, rv, rr, rrs, ch = world(0)
    _, _, fv, fr = gen(0)
    assert len(rv) == NP and np.isfinite(ch).all()
    for j in (0, 17, NP - 1):
        i = WARM + j
        assert ch[j] == pytest.approx(fv[i - WARM:i].sum() / fr[i - WARM:i].sum(), rel=1e-12)   # строго раньше i
    assert abs(ch.mean() - 1 / 1.1) < 0.05


def test_known_answer_sd_ratio_and_mean_diff(estimates):
    a_rv, a_rr = estimates
    assert len(a_rv) == REPS and np.isfinite(a_rv).all() and np.isfinite(a_rr).all()
    ratio = a_rr.std(ddof=1) / a_rv.std(ddof=1)
    print("RR-SYN: sd(â|RV) = %.5f, sd(â|RR*) = %.5f, отношение = %.4f; mean(â|RV) = %.5f, mean(â|RR*) = %.5f, разность = %.5f"
          % (a_rv.std(ddof=1), a_rr.std(ddof=1), ratio, a_rv.mean(), a_rr.mean(), a_rr.mean() - a_rv.mean()))
    assert ratio < 1.0, "sd(â|RR*) должна быть меньше sd(â|RV)"
    assert 0.71 <= ratio <= 0.95
    assert abs(a_rr.mean() - a_rv.mean()) <= 0.01


def test_homogeneity_constant_is_absorbed(guard):
    f0, pi, rv, rr, rrs, ch = world(1)
    base = a_hat(f0, pi, rrs)
    for k in (0.5, 1.1, 2.0):
        assert abs(a_hat(f0, pi, k * rrs) - base) < 1e-6, k          # R: масштаб цели поглощается m и c (Н3)


def test_a_hat_is_the_minimum_of_the_r_loss(guard):
    """Контроль силы оценщика: â — минимум потери (соседние точки не ниже), потеря — `r_loss.rho` при κ = c/m."""
    f0, pi, rv, rr, rrs, ch = world(2)
    c, m = RL.clip_stats(rrs / f0, np.arange(NP))
    ly, lf, p = (torch.as_tensor(np.log(rrs)), torch.as_tensor(np.log(f0)), torch.as_tensor(pi))
    f = lambda a: float(RL.rho(ly - lf - p * a - math.log(m), c / m).mean())
    a = a_hat(f0, pi, rrs)
    assert all(f(a) <= f(a + d) for d in (-0.05, -0.01, 0.01, 0.05)) and f(a) < f(a + 0.2)


def test_uncalibrated_rr_close_to_calibrated(guard):
    """ĉ непостоянна по парам, поэтому не побитно; расхождение ≪ sd(â) ≈ 0,0025 (ĉ в R почти поглощается)."""
    f0, pi, rv, rr, rrs, ch = world(3)
    assert abs(a_hat(f0, pi, rr) - a_hat(f0, pi, rrs)) < 1e-3


def test_this_module_imports_no_real_data_loaders():
    names = {n.module for n in ast.walk(ast.parse(Path(__file__).read_text())) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.endswith(("rr_walk", "cm_walk", "r_walk")) for m in names - {"models_v2.s18"})
    assert not any(a.name.endswith(("rr_walk", "r_walk")) for n in ast.walk(ast.parse(Path(__file__).read_text())) if isinstance(n, ast.ImportFrom) for a in n.names)
