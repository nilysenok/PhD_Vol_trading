"""Р5-RPORT: сверка proc_r с кодом серий S на синтетике (данные SBER не читаются; модули SBER только вызываются).
Сверяются: ρ_κ, c/m, QLIKE, правило решения, блоки (побитно / точно), потеря и градиент `r_loss.loss_r` с подставленной линейной формой, минимум L-BFGS.
Не сверяется целиком `r_walk.choose` / `fit_month`: они обучают архитектуры A2 / C-K с 6 параметрами и стартами по seed, линейной формы в них нет."""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common import proc_r_loss as PL

torch = pytest.importorskip("torch")
RL = pytest.importorskip("models_v2.s18.r_loss")
RW = pytest.importorskip("models_v2.s18.r_walk")


def _data(n=400, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    lnf0 = -5.0 + 0.2 * rng.normal(size=n)
    y = np.exp(lnf0 + X @ [0.5, -0.4, 0.0]) * rng.gamma(4.0, 0.25, n)
    return X, lnf0, y


def test_rho_clip_stats_ell_equal_sber():
    x0 = np.random.default_rng(0).gamma(2.0, 1.0, 500)
    T = np.arange(100, 400)
    assert RL.clip_stats(x0, T) == PL.clip_stats(x0, T)
    u = np.linspace(-3, 6, 200)
    for kap in (1.5, 3.0, 12.0):
        assert np.allclose(RL.rho(torch.as_tensor(u), kap).numpy(), PL.rho(u, kap), atol=1e-13, rtol=0)
    y, f = x0[:50] + 0.1, np.log(x0[50:100] + 0.2)
    assert (RL.ell(y, f) == PL.ell(y, f)).all()


def test_decide_and_blocks_equal_sber():
    rng = np.random.default_rng(1)
    for _ in range(300):
        G = {lam: list(rng.choice([-1.0, 0.0, 1.0], 3)) for lam in PR.GRID}
        assert RW.decide(G, "blocks") == PR.decide(G, "blocks")
        assert RW.decide(G, "single") == PR.decide(G, "single")
    tp = np.datetime64("2018-01-01") + np.arange(900)
    P = np.arange(900)
    for (t1, v1), (t2, v2) in zip(RW.blocks(P, 3), PR.blocks(tp, P, 3, 126)):
        assert (t1 == t2).all() and (v1 == v2).all()


def test_loss_grad_and_minimum_equal_sber_with_linear_form(monkeypatch):
    X, lnf0, y = _data()
    V = SimpleNamespace(rv=torch.as_tensor(y), X=torch.as_tensor(X), lnf0=torch.as_tensor(lnf0), l_pi=torch.ones(len(y), dtype=torch.float64),
                        l_lnb=torch.zeros(len(y), dtype=torch.float64), l_bg=torch.zeros(len(y), dtype=torch.float64))
    monkeypatch.setattr(RL, "lnc_of", lambda v, V_, arch, corr=True: V_.lnf0 + V_.X @ v)
    c, m = PL.clip_stats(y * np.exp(-lnf0), np.arange(len(y)))
    for mode in ("R", "plain"):
        for th in (np.zeros(3), np.array([0.4, -0.3, 0.2])):
            v = torch.as_tensor(th).clone().requires_grad_(True)
            f = RL.loss_r(v, V, "CK", 0.01, c, m, mode)
            f.backward()
            f2, g2 = PL.loss_grad(th, X, lnf0, np.log(y), 0.01, c, m, mode)
            assert float(f) == pytest.approx(f2, abs=1e-12) and np.allclose(v.grad.numpy(), g2, atol=1e-12)

        def fun(x, mode=mode):
            v = torch.as_tensor(x).clone().requires_grad_(True)
            f = RL.loss_r(v, V, "CK", 0.01, c, m, mode)
            f.backward()
            return float(f), v.grad.numpy().astype(float)
        ref = minimize(fun, np.zeros(3), jac=True, method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-10)).x
        assert np.allclose(PL.fit(X, lnf0, y, 0.01, c, m, mode), ref, atol=1e-5)
