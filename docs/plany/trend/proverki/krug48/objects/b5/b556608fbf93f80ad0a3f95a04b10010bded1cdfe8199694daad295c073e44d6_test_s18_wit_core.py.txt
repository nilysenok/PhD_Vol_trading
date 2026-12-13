"""W14-IT, тестировщик: `wit_core` — производные (P1), решатель против независимых способов (P2), B = C (P3), известный перескок (P4), конечность и отказ (P9). Seeds — 94400–94499.
Эталоны — `s18_wit_helpers` (бисекция по h(u), `brentq`, явные формулы J); код пилота в эталонах не используется. Мутанты — копии `wit_core.py` в scratchpad через `WIT_MUT_DIR`."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import s18_wit_helpers as H

T, K = H.T, H.K
rel = lambda a, b: np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(b))


@pytest.fixture(autouse=True)
def _guard():
    before = H.real_state()
    yield
    assert H.real_state() == before and T.ALLOW_REAL_IT[0] is False, "тест не должен трогать боевые IT/FREEZE, ADMIT.*, W14/IT и открывать реальную RV"


# ---------------- P1: производные ----------------
def _soft(n=2000, seed=94401):
    uq, lnY, lnB, lnC, kap, eta = H.cases(np.random.default_rng(seed), n, wide=False)
    p = np.random.default_rng(seed + 1).uniform(0.02, 0.98, n)
    return p, expit(uq), eta, (lnY, lnB, lnC, kap)


def _Lr(p, lnY, lnB, lnC, kap):
    F = np.exp((1 - p) * lnB + p * lnC + kap)
    r = np.exp(lnY) / F
    return r - np.log(r) - 1.0


def _KLr(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def test_deriv_values_equal_explicit_formulas():
    p, q, eta, a = _soft()
    assert np.max(rel(T.L(p, *a), _Lr(p, *a))) <= 1e-12 and np.max(rel(T.KL(p, q), _KLr(p, q))) <= 1e-13
    assert np.max(rel(T.J(p, q, eta, *a), _Lr(p, *a) + _KLr(p, q) / eta)) <= 1e-12


def test_deriv_first_and_second_vs_numerical_of_independent_functions():
    p, q, eta, a = _soft()
    fs = (("L", lambda x: _Lr(x, *a), T.dL(p, *a), T.d2L(p, *a)), ("KL", lambda x: _KLr(x, q), T.dKL(p, q), T.d2KL(p)),
          ("J", lambda x: _Lr(x, *a) + _KLr(x, q) / eta, T.dJ(p, q, eta, *a), T.d2J(p, q, eta, *a)))
    for nm, f, f1, f2 in fs:
        e1 = np.max(rel((f(p + 1e-6) - f(p - 1e-6)) / 2e-6, f1))
        e2 = np.max(rel((f(p + 1e-4) - 2 * f(p) + f(p - 1e-4)) / 1e-8, f2))
        assert e1 <= 1e-6 and e2 <= 1e-4, (nm, e1, e2)


def test_deriv_second_is_derivative_of_first_and_J_second_positive():
    p, q, eta, a = _soft()
    d2 = T.d2J(p, q, eta, *a)
    num = (T.dJ(p + 1e-6, q, eta, *a) - T.dJ(p - 1e-6, q, eta, *a)) / 2e-6
    assert np.max(rel(num, d2)) <= 1e-6
    assert d2.min() > 0 and (d2 >= 1.0 / (eta * p * (1 - p)) - 1e-12).all(), "J'' ≥ KL''/η > 0"
    assert np.allclose(T.d2L(p, *a), (a[2] - a[1]) ** 2 * np.exp(a[0] - ((1 - p) * a[1] + p * a[2] + a[3])), rtol=1e-12), "L'' = c²·r"


def test_deriv_h_of_u_equals_dJ_in_logit_coordinate():
    p, q, eta, a = _soft()
    assert np.max(rel(T.h_of_u(logit(p), logit(q), a[0], a[1], a[2], a[3], eta), T.dJ(p, q, eta, *a))) <= 1e-9


def test_deriv_kl_known_answers_and_order_is_p_given_q():
    p, q = 0.8, 0.5
    want = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)
    assert abs(float(T.KL(p, q)) - want) <= 1e-15 and abs(float(T.KL(p, q)) - float(T.KL(q, p))) > 1e-2, "несимметрично: порядок KL(p‖q) важен"
    rev = 0.5 * math.log(0.5 / 0.8) + 0.5 * math.log(0.5 / 0.2)
    assert abs(float(T.KL(p, q)) - rev) > 1e-2, "KL(q‖p) — не то"
    assert float(T.KL(0.3, 0.3)) == 0.0 and abs(float(T.dKL(0.8, 0.5)) - math.log(4.0)) <= 1e-15 and abs(float(T.d2KL(0.5)) - 4.0) <= 1e-15


def test_deriv_L_known_answer_kappa_in_F_and_sign():
    lnY, lnB, lnC, k = 0.6, 0.0, 1.0, 0.0
    assert abs(float(T.dL(0.5, lnY, lnB, lnC, k)) - (1 - math.exp(0.1))) <= 1e-15, "L'(½) = c(1 − r) = −0,10517"
    assert float(T.dL(0.5, lnY, lnB, lnC, 0.2)) != float(T.dL(0.5, lnY, lnB, lnC, 0.0)), "κ входит в F(p)"
    assert abs(float(T.dL(0.5, lnY, lnB, lnC, 0.2)) - (1 - math.exp(0.6 - 0.7))) <= 1e-15
    assert abs(float(T.d2L(0.5, lnY, lnB, lnC, 0.0)) - math.exp(0.1)) <= 1e-15


# ---------------- P2: решатель против независимых способов ----------------
def _solve_all(n=600, seed=94402):
    uq, lnY, lnB, lnC, kap, eta = H.cases(np.random.default_rng(seed), n)
    rows = []
    for t in range(n):
        a = (float(uq[t]), float(lnY[t]), float(lnB[t]), float(lnC[t]), float(kap[t]), float(eta[t]))
        rows.append((a, T.prox_step(*a)))
    return rows


def test_solver_equals_two_independent_solvers_within_declared_accuracy():
    rows = _solve_all()
    for a, (u, it, ug) in rows:
        ua, ub = H.ref_u(*a), H.ref_u_brent(*a)
        assert abs(ua - ub) <= 1e-12 * max(1.0, abs(ua)), "оракулы расходятся друг с другом"
        assert abs(expit(u) - expit(ua)) <= 1e-12 and abs(u - ua) <= 1e-10 * max(1.0, abs(u)), (a, u, ua)
        assert 1 <= it <= 200 or (it == 0 and a[3] == a[2])
        assert a[5] * abs(H.hu(u, *a)) <= 1e-11 * max(1.0, abs(u)), "невязка η|J'| (объявлено 1e-12; запас на округление эталона)"
        assert min(a[0], ug) - 1e-12 <= u <= max(a[0], ug) + 1e-12, "корень в скобке [u_q; u_GT]"


def test_solver_residual_declared_1e12_on_moderate_cases():
    uq, lnY, lnB, lnC, kap, eta = H.cases(np.random.default_rng(94403), 600, wide=False)
    for t in range(600):
        a = (float(uq[t]), float(lnY[t]), float(lnB[t]), float(lnC[t]), float(kap[t]), float(eta[t]))
        u = T.prox_step(*a)[0]
        assert a[5] * abs(H.hu(u, *a)) <= 1e-12 * max(1.0, abs(u)), a


def test_solver_minimises_J_on_dense_grid():
    grid = np.linspace(1e-5, 1 - 1e-5, 100000)
    for a, (u, it, ug) in _solve_all(150, 94404):
        q, p = float(expit(a[0])), float(expit(u))
        jh, jg = float(H.J_ref(p, q, a[5], *a[1:5])), float(H.J_ref(grid, q, a[5], *a[1:5]).min())
        assert jh <= jg + 1e-15 * max(1.0, abs(jh)), (a, jh, jg)


def test_solver_deterministic_one_start_and_stateless():
    a = (0.3, 0.7, 0.1, 0.9, 0.05, 6.0)
    r1 = T.prox_step(*a)
    T.prox_step(-2.0, 5.0, 0.0, -1.0, 0.0, 20.0)
    assert T.prox_step(*a) == r1 and T.prox_step(*a) == r1


def test_solver_starts_at_u_q(monkeypatch):
    calls, orig = [], T.ratio
    monkeypatch.setattr(T, "ratio", lambda p, *a: calls.append(float(p)) or orig(p, *a))
    uq = 1.3
    T.prox_step(uq, 0.9, 0.0, 1.0, 0.0, 14.85)
    assert calls[0] == calls[1] == float(expit(uq)), "g(q) и первая итерация — в точке q = expit(u_q); старт — u_q, перебора стартов нет"


def test_solver_not_stopping_after_first_newton_and_iteration_count():
    us, it, ug = T.prox_step(0.0, 0.6, 0.0, 1.0, 0.0, 14.85)
    c, r = 1.0, math.exp(0.6 - 0.5)
    u1 = 0.0 - 14.85 * c * (1 - r) / (1 + 14.85 * c * c * r * 0.25)
    assert abs(us - u1) > 1e-3, "решение — не первый шаг Ньютона (линеаризация разд. 2.4 (е))"
    assert it == 5, "CARD разд. 7 P4: 5 итераций от старта u_q"


def test_solver_between_q_and_gt_no_overshoot_and_L_not_larger():
    uq, lnY, lnB, lnC, kap, eta = H.cases(np.random.default_rng(94405), 400)
    for t in range(400):
        a = (float(uq[t]), float(lnY[t]), float(lnB[t]), float(lnC[t]), float(kap[t]), float(eta[t]))
        u, it, ug = T.prox_step(*a)
        c, q, p = a[3] - a[2], float(expit(a[0])), float(expit(u))
        assert abs(u - a[0]) <= abs(ug - a[0]) + 1e-10 and (u - a[0]) * (ug - a[0]) >= -1e-12, "направление GT, длина не больше"
        po = min(1.0, max(0.0, (a[1] - a[2] - a[4]) / c))
        assert min(q, po) - 1e-9 <= p <= max(q, po) + 1e-9, "нет перескока через ex-post-оптимум пары"
        assert float(T.L(p, *a[1:5])) <= float(T.L(q, *a[1:5])) + 1e-9 * max(1.0, abs(float(T.L(q, *a[1:5]))))


DEFECT_ARGS = [(5.2652552902209555, 4.197476519315836, 4.160123677868376, 3.235142268196335, 0.0, 8.937518441266171),     # синтетический мир (а), Y пар t⁺ > D ×5, 2022-09-27, пара 1149
               (5.3, 1.0 + H.lnf(float(expit(5.3)), 0.0, -0.9, 0.0), 0.0, -0.9, 0.0, 15.0)]                                  # сетка: q = 0,995, r(q) = e, c = −0,9, η = 15


# Дефект (Ньютон скачет внутри почти не сжимающейся скобки, 200 итераций без остановки) исправлен автором, CARD ↺ 4: бисекция при слабом сжатии (rtsafe); xfail снят.
@pytest.mark.parametrize("args", DEFECT_ARGS)
def test_defect_solver_converges_where_newton_oscillates_inside_bracket(args):
    u, it, ug = T.prox_step(*args)
    assert it <= 200 and abs(u - H.ref_u(*args)) <= 1e-10 * max(1.0, abs(u)) and abs(H.ref_u(*args) - H.ref_u_brent(*args)) <= 1e-12


# ---------------- P3: B = C ----------------
@pytest.mark.parametrize("q", [0.73, 0.5, 0.123, 0.999])
def test_b_eq_c_prox_step_returns_u_q_bitwise_zero_iterations(q):
    uq = float(logit(q))
    for kap, eta, lnY in ((0.0, 14.85, 0.7), (0.3, 1.0, -2.0), (0.0, 1e-3, 5.0)):
        assert T.prox_step(uq, lnY, 0.3, 0.3, kap, eta) == (uq, 0, uq)
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        assert T.prox_step(uq, 0.7, 0.0, 1.0, 0.0, bad)[:2] == (uq, 0), "η не определён / ≤ 0: шаг 0"


def test_b_eq_c_print_before_after_mixing_card_example():
    us, it, _ = T.prox_step(float(logit(0.73)), 0.7, 0.3, 0.3, 0.0, 14.85)
    al = 0.02
    nx = float(expit(logit((1 - al) * expit(us) + al / 2)))
    print("b_eq_c: p* = %.17g, π_next = %.17g" % (float(expit(us)), nx))
    assert it == 0 and abs(float(expit(us)) - 0.73) <= 1e-15 and abs(nx - 0.7254) <= 1e-15


def test_b_eq_c_pass_equals_gt_pass_bitwise_only_mixing():
    m = H.mini(n=60, seed=94411)
    m = dict(m, C=m["B"].copy(), a0=np.full(60, 0.02), a1=np.full(60, 0.02))
    oi, og = H.call(T, m, "it"), K.pass_(m["Y"], m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], m["eta"], m["a0"], m["a1"], "g")
    for k in ("pi", "pi0", "pi1", "X", "F"):
        assert np.array_equal(oi[k], og[k]), k
    pr = oi["n_it"] >= 0
    assert pr.sum() > 40 and (oi["n_it"][pr] == 0).all(), "ветка B = C не идёт в решатель (счётчик итераций)"
    assert np.allclose(oi["pi_next"][pr], 0.98 * expit(oi["u_q"][pr]) + 0.01, rtol=0, atol=1e-15), "только подмешивание: (1 − α)q + α/2"
    assert (oi["u_star"][pr] == oi["u_q"][pr]).all()


def test_eta_zero_gives_half_everywhere():
    m = H.mini(n=60, seed=94412)
    o = H.call(T, m, "it", eta=np.zeros(60))
    assert np.max(np.abs(o["pi"] - 0.5)) <= 1e-15 and (o["n_it"][o["n_it"] >= 0] == 0).all()


# ---------------- P4: известный перескок ----------------
def _overshoot_inputs():
    d = pd.bdate_range("2020-01-01", periods=4).to_numpy("datetime64[ns]")
    one = np.ones(3)
    return dict(Y=np.full(3, math.exp(0.6)), B=one, C=np.full(3, math.e), s=np.zeros(3, int), d=d[:3], tp=d[1:4], kappa=np.zeros(3), on=np.zeros(3, bool), eta=np.array([np.nan, 14.85, 14.85]), a0=np.full(3, 0.02), a1=np.full(3, 0.02))


def test_overshoot_known_answer_through_both_real_passes():
    m = _overshoot_inputs()
    og = K.pass_(m["Y"], m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], m["eta"], m["a0"], m["a1"], "g")
    oi = H.call(T, m, "it")
    g0 = float(og["g"][0])
    p_gt = float(expit(-14.85 * g0))
    p_it, it = float(oi["p_star"][0]), int(oi["n_it"][0])
    assert abs(g0 - (-0.10517)) <= 1e-6 and abs(p_gt - 0.82661) <= 1e-6 and p_gt > 0.6, "явный шаг перескакивает p° = 0,6"
    assert abs(p_it - 0.578817) <= 1e-6 and 0.5 < p_it < 0.6 and it == 5
    assert abs(float(oi["u_gt"][0]) - (-14.85 * g0)) <= 1e-12, "u_GT = u_q − η·g(q)"
    assert abs(float(og["pi0"][1]) - 0.82008) <= 5e-6 and abs(float(oi["pi"][1]) - 0.577241) <= 1e-6, "после подмешивания α = 0,02: GT 0,82008, IT 0,577241"
    A = (0.6, 0.0, 1.0, 0.0)
    L, J = (lambda p: float(T.L(p, *A))), (lambda p: float(T.J(p, 0.5, 14.85, *A)))
    assert abs(L(0.5) - 0.005171) <= 1e-6 and abs(L(p_gt) - 0.023842) <= 1e-6 and abs(L(p_it) - 0.000226) <= 1e-6
    assert abs(J(p_it) - 0.001066) <= 1e-6 and abs(J(p_gt) - 0.039460) <= 1e-6 and J(p_it) < J(p_gt)
    assert abs(float(oi["u_star"][0]) + 14.85 * (1 - math.exp(0.6 - p_it))) <= 1e-12, "невязка условия первого порядка"


# ---------------- P9: конечность и отказ ----------------
@pytest.mark.parametrize("r", [1e8, 1e-8, 1e4, 1e100, 1e-100])
def test_finite_scalar_extreme_ratios(r):
    al, mx = 0.02, 0
    for c in (0.3, -0.3, 1e-9):
        for q in (0.005, 0.5, 0.995):
            for e in (0.1, 14.85, 1e3):
                lnY = math.log(r) + H.lnf(q, 0.0, c, 0.0)
                us, it, _ = T.prox_step(float(logit(q)), lnY, 0.0, c, 0.0, e)
                pn = float(expit(logit((1 - al) * expit(us) + al / 2)))
                assert np.isfinite(us) and al / 2 - 1e-15 <= pn <= 1 - al / 2 + 1e-15 and it <= 200, (r, c, q, e)
                mx = max(mx, it)
    assert mx > 0


def test_finite_pass_with_injected_extremes():
    m = H.mini(n=80, seed=94413)
    Y = m["Y"].copy()
    for j, f in ((10, 1e8), (20, 1e-8), (30, 1e4)):
        Y[j] *= f
    o = H.call(T, m, "it", Y=Y)
    assert np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(o["u_star"][o["n_it"] >= 0]).all()
    assert min(o["pi0"].min(), o["pi1"].min()) >= 0.005 - 1e-12 and max(o["pi0"].max(), o["pi1"].max()) <= 0.995 + 1e-12


def test_overflow_ratio_is_solver_error_not_substitution():
    with pytest.raises(T.ITSolverError):
        T.prox_step(0.0, 800.0, 0.0, 1.0, 0.0, 1.0)
    assert issubclass(T.ITSolverError, RuntimeError)


@pytest.mark.parametrize("col,val", [("Y", np.nan), ("Y", 0.0), ("Y", -1.0), ("B", np.nan), ("B", 0.0), ("C", -2.0), ("C", np.inf), ("kappa", np.nan), ("kappa", np.inf), ("a0", np.nan), ("a1", np.inf)])
def test_finite_bad_input_is_systemexit_with_date_no_substitution(col, val):
    m = H.mini(n=40, seed=94414)
    x = np.asarray(m[col], float).copy()
    x[7] = val
    with pytest.raises(SystemExit) as e:
        H.call(T, m, "it", **{col: x})
    assert str(m["d"][7])[:10] in str(e.value), "отказ с датой (Д4)"


def test_maxit_one_gives_solver_error_with_date_and_pair(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(T, "MAXIT", 1)
        with pytest.raises(T.ITSolverError):
            T.prox_step(0.0, 0.6, 0.0, 1.0, 0.0, 14.85)
        m = H.mini(n=40, seed=94415)
        with pytest.raises(T.ITSolverError) as e:
            H.call(T, m, "it")
        assert e.value.j is not None and e.value.d is not None and str(e.value.d)[:4] == "2020" and "j =" in str(e.value)
    assert T.MAXIT == 200 and T.prox_step(0.0, 0.6, 0.0, 1.0, 0.0, 14.85)[1] == 5


def test_real_rv_guard_it_step_refused_before_allow_real_it():
    r = np.exp(np.random.default_rng(94416).normal(0, 0.1, 30)).view(K.RealRV)
    m = H.mini(n=30, seed=94417)
    for step in ("it", "gt"):
        with pytest.raises(SystemExit):
            H.call(T, m, step, Y=r)
    assert T.ALLOW_REAL_IT[0] is False and K.ALLOW_REAL_G[0] is False
