"""W12-CL, `wcl_model`: известные ответы. HARQ-J — МНК, σ̂² = rss/(n − 6), F = exp(f + σ̂²/2) против нормальных уравнений; Realized GARCH — фильтр и NLL против своего цикла,
формула E[RV_{t+1}] против квадратуры (не против той же формулы), восстановление параметров на синтетике (seeds 83010, 83011), границы и старты по CARD разд. 6. Реальная RV не читается."""
import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("wcl_h", Path(__file__).with_name("test_s18_wcl_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
M = H.RM


def test_harq_ols_known_answer_and_ddof6_and_exp_correction():
    H.inv_ols(M)


def test_harq_s2_is_rss_over_n_minus_6_not_n():
    rng = np.random.default_rng(83010)
    X = np.column_stack([np.ones(60), rng.standard_normal((60, 5))])
    y = rng.standard_normal(60)
    b, s2 = M.ols(X, y)
    e = y - X @ b
    assert abs(s2 - e @ e / 54) < 1e-13 and abs(s2 - e @ e / 60) > 1e-3


def test_rg_filter_nll_bounds_starts_against_own_loop():
    H.inv_filt_nll(M)


def test_rg_filter_uses_past_x_not_current():
    """ln h_t не зависит от ln x_t (только от x_{t−1}): подмена x_t не меняет lh[t] — защита от заглядывания."""
    r, lx, _ = M.world_rg(np.random.default_rng(83011), 50)
    th, rs = M.TH, np.zeros(50, bool)
    a = np.asarray(M.filt(lx, rs, th, 0.3))
    lx2 = lx.copy()
    lx2[30] += 5
    b = np.asarray(M.filt(lx2, rs, th, 0.3))
    assert np.array_equal(a[:31], b[:31]) and (a[31] != b[31])


def test_rg_forecast_formula_equals_quadrature_expectation():
    H.inv_rg_formula(M)


def test_rg_forecast_formula_monte_carlo_three_worlds():
    rng = np.random.default_rng(83040)
    for th, lhn in ((M.TH.copy(), 0.7), (np.array([0, 0.5, 0.4, 0.1, 0.9, -0.3, 0.15, np.log(0.25)]), 0.7), (np.array([0, 0.5, 0.4, -0.2, 1.1, 0.2, -0.20, np.log(0.10)]), -0.4)):
        z, u = rng.standard_normal(1_000_000), rng.standard_normal(1_000_000) * np.exp(th[7] / 2)
        x = np.exp(th[3] + th[4] * lhn + th[5] * z + th[6] * (z * z - 1) + u)
        se = x.std() / 1000.0
        assert abs(float(M.rg_f_formula(th, lhn)) - x.mean()) < 4.5 * se


def test_rg_recovery_two_seeds():
    for sd in (83010, 83011):
        H.inv_rg_recovery(M, sd)


def test_rg_fit_is_deterministic_and_picks_minimum_of_two_starts():
    r, lx, _ = M.world_rg(np.random.default_rng(83012), 800)
    rs = np.zeros(800, bool)
    a, b = M.fit_rg(r, lx, rs), M.fit_rg(r, lx, rs)
    assert np.array_equal(a["th"], b["th"]) and a["nll"] == b["nll"] and a["start"] in (0, 1)
    h0 = a["h0"]
    from scipy.optimize import minimize
    f = [minimize(M._f, np.clip(s, [x[0] for x in M.BND], [x[1] for x in M.BND]), args=(r, lx, rs, h0), jac=M._grad, method="L-BFGS-B", bounds=M.BND,
                  options=dict(maxiter=300, ftol=1e-10, gtol=1e-7)).fun for s in M.starts(r, lx)]
    assert abs(a["nll"] - min(f)) < 1e-12


def test_rg_gradient_is_central_difference_of_nll():
    r, lx, _ = M.world_rg(np.random.default_rng(83013), 300)
    rs = np.zeros(300, bool)
    th = M.TH.copy()
    g = M._grad(th, r, lx, rs, 0.2)
    for i in range(8):
        e = np.zeros(8)
        e[i] = 1e-4
        num = (H.own_nll(r, lx, rs, th + e, 0.2) - H.own_nll(r, lx, rs, th - e, 0.2)) / 2e-4
        assert abs(g[i] - num) < 1e-5 * max(1.0, abs(num))
