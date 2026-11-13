"""IV-MODEL (Ж-266, S_IV_SPEC разд. 2, 3, 5): известные ответы, вложение, a не штрафуется, guard выпуска. Мутации IV-M1, M6, M12."""
import numpy as np
import pytest

import test_s18_iv_model_h as H

M = H.load()


def test_loss_equals_reference_both_links():
    y, X, w = H.sample(500, 4, 1)
    w = w + 0.01
    for link in ("inv", "log"):
        for lam in (0.0, 0.3):
            assert abs(M.loss(w, y, X, lam, link) - H.ref_loss(w, y, X, lam, link)) < 1e-12


def test_ivc_closed_form_one_over_one_plus_a_is_mean_y():
    y, X, _ = H.sample(800, 4, 2)
    w = M.fit(y, X[:, :0], 0.0, "inv")
    assert len(w) == 1
    assert abs(1.0 / (1.0 + w[0]) - y.mean()) < 1e-13


def test_foc_level_and_slopes_a_unpenalized_known_answer():
    """mean(y − 1/u) = 0 (уровень, a не штрафуется — IV-M6) и mean[(y − 1/u)φ] = −2λθ (разд. 2, условия 1-го порядка)."""
    y, X, _ = H.sample(1500, 4, 3)
    for lam in (0.0, 0.3, 3.0):
        w = M.fit(y, X, lam, "inv")
        r = y - 1.0 / H.u_of(w, X)
        assert abs(r.mean()) < 1e-9
        assert np.abs((r[:, None] * X).mean(axis=0) + 2 * lam * w[1:]).max() < 1e-9


def test_a_not_penalized_even_for_huge_lambda_gives_ivc():
    """φ ⊥ y и λ → ∞: решение = IV-C (M.G3): θ → 0, a = IV-C."""
    rng = np.random.default_rng(4)
    y = rng.gamma(30.0, 1 / 30.0, 1000)
    X = rng.standard_normal((1000, 4))
    wc = M.fit(y, X[:, :0], 0.0, "inv")
    w = M.fit(y, X, 1e9, "inv")
    assert np.abs(w[1:]).max() < 1e-8 and abs(w[0] - wc[0]) < 1e-6


def test_penalty_on_a_changes_nothing_in_derivative_of_a():
    y, X, w = H.sample(400, 4, 5)
    f = lambda v: M.loss(v, y, X, 5.0, "inv")
    g = lambda v: M.loss(v, y, X, 0.0, "inv")
    d = np.zeros_like(w)
    d[0] = 1e-3
    assert abs((f(w + d) - f(w)) - (g(w + d) - g(w))) < 1e-12


def test_nesting_theta_zero_is_ivc_bitwise_and_a_theta_zero_is_f0():
    y, X, _ = H.sample(300, 4, 6)
    wc = M.fit(y, X[:, :0], 0.0, "inv")
    lnr_c, _ = M.predict_lnf(np.concatenate([wc, np.zeros(4)]), X, "inv")
    assert np.all(lnr_c == lnr_c[0]) and lnr_c[0] == -np.log(1.0 + wc[0])
    lnr_0, g0 = M.predict_lnf(np.zeros(5), X, "inv")
    assert np.all(lnr_0 == 0.0) and int(np.sum(g0)) == 0


def test_lambda_zero_month_logic_same_path_bitwise_for_theta_zero():
    """Тот же путь predict_lnf: w = (a, 0…0) ≡ F0·mean(y) побитно в любых X (IV-M12)."""
    y, X, _ = H.sample(300, 4, 7)
    wc = M.fit(y, X[:, :0], 0.0, "inv")
    lnr_a, _ = M.predict_lnf(np.concatenate([wc, np.zeros(4)]), X, "inv")
    lnr_b, _ = M.predict_lnf(np.concatenate([wc, np.zeros(4)]), 7.0 * X + 3.0, "inv")
    assert np.array_equal(lnr_a, lnr_b)


def test_beta_zero_ivl_equals_ivc():
    y, X, _ = H.sample(900, 4, 8)
    wl = M.fit(y, X[:, :0], 0.0, "log")
    wc = M.fit(y, X[:, :0], 0.0, "inv")
    assert abs(wl[0] - np.log(y.mean())) < 1e-13
    lnr_l, _ = M.predict_lnf(np.concatenate([wl, np.zeros(4)]), X, "log")
    lnr_c, _ = M.predict_lnf(np.concatenate([wc, np.zeros(4)]), X, "inv")
    assert np.abs(np.exp(lnr_l) - np.exp(lnr_c)).max() < 1e-13


def test_guard_floor_025_and_counter_on_issue():
    X = np.array([[0.0], [1.0], [2.0], [-1.0]])
    w = np.array([0.0, -0.5])
    u = H.u_of(w, X)
    assert u.tolist() == [1.0, 0.5, 0.0, 1.5]
    lnr, g = M.predict_lnf(w, X, "inv")
    assert int(np.sum(g)) == 1
    assert np.allclose(lnr, -np.log(np.maximum(u, 0.25)), atol=0, rtol=1e-15)
    w2 = np.array([0.0, -0.3])
    _, g2 = M.predict_lnf(w2, X, "inv")
    assert int(np.sum(g2)) == 0  # u = (1; 0,7; 0,4; 1,3) — не ниже 0,25
    w3 = np.array([0.0, -0.4])
    lnr3, g3 = M.predict_lnf(w3, X, "inv")
    assert int(np.sum(g3)) == 1 and lnr3[2] == -np.log(0.25)


def test_guard_not_triggered_when_u_ge_025_exactly_025_is_not_counted():
    X = np.array([[0.0], [1.5]])
    lnr, g = M.predict_lnf(np.array([0.0, -0.5]), X, "inv")  # u = 0.25 на второй строке
    assert int(np.sum(g)) == 0 and lnr[1] == -np.log(0.25)
