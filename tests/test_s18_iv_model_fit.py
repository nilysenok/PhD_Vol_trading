"""IV-MODEL (Ж-266, S_IV_SPEC разд. 3, 5): градиент, выпуклость, состоятельность, u > 0 на обучении (IV-M1), отказ при неостановке."""
import numpy as np
import pytest

import test_s18_iv_model_h as H

M = H.load()


@pytest.mark.parametrize("link", ["inv", "log"])
def test_fit_is_stationary_point_against_central_differences(link):
    y, X, _ = H.sample(1200, 4, 11)
    for lam in (0.0, 0.1, 1.0):
        w = M.fit(y, X, lam, link)
        g = H.num_grad(lambda v: M.loss(v, y, X, lam, link), w)
        assert np.abs(g).max() < 1e-7


@pytest.mark.parametrize("link", ["inv", "log"])
def test_gradient_points_to_ref_loss_five_points(link):
    """loss модуля = эталон в 5 точках и численный градиент эталона = модуля (разностями, ≤ 1e-7 отн.)."""
    y, X, w0 = H.sample(300, 4, 12)
    rng = np.random.default_rng(0)
    for _ in range(5):
        w = w0 + 0.02 * rng.standard_normal(5)
        gm = H.num_grad(lambda v: M.loss(v, y, X, 0.2, link), w)
        gr = H.num_grad(lambda v: H.ref_loss(v, y, X, 0.2, link), w)
        assert np.abs(gm - gr).max() <= 1e-7 * max(1.0, np.abs(gr).max())


@pytest.mark.parametrize("link", ["inv", "log"])
def test_hessian_positive_definite_and_midpoint_convex(link):
    y, X, _ = H.sample(600, 4, 13)
    w = M.fit(y, X, 0.1, link)
    ev = np.linalg.eigvalsh(H.num_hess(lambda v: M.loss(v, y, X, 0.1, link), w))
    assert ev.min() > 1e-4
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = w + 0.03 * rng.standard_normal(5), w + 0.03 * rng.standard_normal(5)
        if link == "inv" and (H.u_of(a, X).min() <= 0 or H.u_of(b, X).min() <= 0):
            continue
        f = lambda v: M.loss(v, y, X, 0.1, link)
        assert f((a + b) / 2) <= (f(a) + f(b)) / 2 + 1e-12


def test_consistency_theta_hat_to_theta_star_as_n_grows_lambda_zero():
    errs = []
    for n in (1500, 150000):
        y, X, ws = H.sample(n, 3, 21, theta=[0.10, -0.05, 0.04], shape=30.0)
        w = M.fit(y, X, 0.0, "inv")
        errs.append(np.linalg.norm(w - ws))
    assert errs[1] < 0.005 and errs[1] < errs[0]


def test_free_a_false_keeps_a_zero():
    y, X, _ = H.sample(500, 4, 14)
    w = M.fit(y, X, 0.1, "inv", free_a=False)
    assert w[0] == 0.0


def test_ridge_shrinks_and_lambda_monotone():
    y, X, _ = H.sample(400, 4, 15)
    n0, n1, n2 = (np.linalg.norm(M.fit(y, X, lam, "inv")[1:]) for lam in (0.0, 0.3, 3.0))
    assert n0 > n1 > n2


def hard_case():
    """Слабая выборка, где полный шаг Ньютона из u ≡ 1 выводит u ≤ 0 (проверено ниже эталонным шагом)."""
    rng = np.random.default_rng(31)
    X = rng.standard_normal((200, 3)) * 0.5
    y = rng.gamma(20.0, 1.0 / 20.0, 200) * 4.0
    return y, X


def test_hard_case_undamped_newton_step_leaves_feasible_region():
    y, X = hard_case()
    A = np.hstack([np.ones((len(y), 1)), X])
    g = A.T @ (y - 1.0) / len(y)  # ∇ при u ≡ 1
    d = -np.linalg.solve(A.T @ A / len(y), g)  # полный шаг Ньютона без демпфирования
    assert (1.0 + A @ d).min() < 0


@pytest.mark.parametrize("lam", [0.0, 0.01])
def test_fit_keeps_u_positive_on_every_newton_step_and_reaches_optimum(lam):
    """IV-M1: u_T > 0 после каждого принятого шага (trace — min u по шагам) и в решении; шаги, было бы u ≤ 0, демпфируются."""
    y, X = hard_case()
    tr = []
    w = M.fit(y, X, lam, "inv", trace=tr)
    assert len(tr) >= 2 and min(tr) > 0 and np.all(np.isfinite(w)) and H.u_of(w, X).min() > 0
    g = H.num_grad(lambda v: M.loss(v, y, X, lam, "inv"), w)
    assert np.abs(g).max() < 1e-7


def test_non_stopping_newton_is_refusal_not_substitution():
    """y < 0: потеря не ограничена снизу — Ньютон не останавливается; ожидается SystemExit (разд. 3), а не подстановка."""
    rng = np.random.default_rng(41)
    X = rng.standard_normal((100, 2))
    with pytest.raises(SystemExit):
        M.fit(-np.ones(100), X, 0.0, "inv")


def test_iteration_cap_reached_is_systemexit_not_last_iterate(monkeypatch):
    y, X = hard_case()
    monkeypatch.setattr(M, "MAX_IT", 1)
    with pytest.raises(SystemExit):
        M.fit(y, X, 0.0, "inv")


def test_nonfinite_input_is_refusal():
    y, X, _ = H.sample(100, 2, 16)
    y[3] = np.nan
    with pytest.raises(SystemExit):
        M.fit(y, X, 0.0, "inv")
