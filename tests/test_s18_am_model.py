"""AM-MODEL (тестировщик): архитектура CKQ контроля S-AMX (S_AM_SPEC разд. 2, 4, 10; GATES_AM M.G1–M.G3).
Известный ответ forward_q; вложение θ_q = 0 ⇒ ln C = C-K побитно (AM-M11); q ≡ 0 ⇒ подгонка = C-K ≤ 1e-6; градиент autograd = численный по 7;
границы γ ∈ [0, 1], θ_q ∈ [−3, 3]; штраф по 7. Боевой модуль или копия-мутант (AM_MODEL_PATH, scratchpad). Тесты не пишут в data/, docs/."""
import numpy as np
import pytest
import torch

from s18_am_model_helpers import CM, RL, ZERO7, load, lnc7, make_view, r_loss_q, theta7, x0_c_m
from s18_cm_guard import guard_real_files  # noqa: F401  (autouse)

am = load()
TH6 = [0.4, 0.6, 0.1, -0.1, -0.3, 0.2]


def rand7(seed, scale=0.5):
    g = np.random.default_rng(seed)
    v = g.uniform(-1, 1, 7) * scale
    v[:2] = np.abs(v[:2])
    return torch.as_tensor(v)


def test_n_par_is_seven():
    assert am.N_PAR == 7


def test_forward_q_known_answer_by_hand():
    """ln C = ln(cfg8·(1 + ŝ_c·expm1(η_c) + ŝ_p·expm1(η_p))), η_X = γ_X·ln(Ĥ_X/A_X) + θ_X0 + θ_X1·z_X + θ_q·q (q — в обоих)."""
    D, V, q = make_view(40, seed=3)
    v = torch.as_tensor([0.5, 0.3, 0.05, -0.04, 0.2, -0.1, 0.35], dtype=torch.float64)
    xc, xp = np.log(D.Hc / (D.sc * D.c8)), np.log(D.Hp / (D.sp * D.c8))
    qq = q.numpy()
    ec = 0.5 * xc + 0.05 + 0.2 * D.zc + 0.35 * qq
    ep = 0.3 * xp - 0.04 - 0.1 * D.zp + 0.35 * qq
    want = np.log(D.c8 * (1 + D.sc * np.expm1(ec) + D.sp * np.expm1(ep)))
    assert np.abs(lnc7(am, v, V, q).numpy() - want).max() <= 1e-12


def test_theta_q_does_not_touch_uncovered_share():
    """ŝ_u = 1 − ŝ_c − ŝ_p не получает θ_q: при ŝ_c = ŝ_p = 0 ln C = ln cfg8 при любом θ_q."""
    D, V, q = make_view(30, seed=4)
    V.sc, V.sp = torch.zeros_like(V.sc), torch.zeros_like(V.sp)
    v = torch.as_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=torch.float64)
    assert np.abs(lnc7(am, v, V, q).numpy() - np.log(D.c8)).max() <= 1e-12


def test_q_is_taken_pair_by_pair_without_shift():
    D, V, q = make_view(30, seed=5)
    v = torch.as_tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    a = lnc7(am, v, V, q).numpy()
    b = lnc7(am, v, V, torch.roll(q, 1)).numpy()
    assert np.abs(a - b).max() > 1e-3                                    # привязка q к паре различима
    assert np.abs(a - lnc7(am, v, V, q.clone()).numpy()).max() == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_nest_theta_q_zero_equals_ck_bitwise(seed):
    """AM-M11 (вложение): θ_q = 0 ⇒ ln C = ln(cfg8·𝓜_CK) побитно, при любых θ₁…₆ и любом q."""
    D, V, q = make_view(120, seed=seed, theta6=TH6, q_sd=3.0)
    v6 = rand7(seed + 7)[:6]
    v7 = torch.cat([v6, torch.zeros(1, dtype=torch.float64)])
    want = torch.log(V.c8 * CM.forward(v6, V, "CK")["M"]).numpy()
    assert (lnc7(am, v7, V, q).numpy() == want).all()
    assert (lnc7(am, ZERO7, V, q).numpy() == np.log(D.c8)).all()        # все 7 нулей ⇒ C = cfg8


def test_theta_q_nonzero_breaks_nesting_known_direction():
    D, V, q = make_view(120, seed=1, theta6=TH6)
    v = torch.zeros(7, dtype=torch.float64)
    v[6] = 0.3
    assert np.abs(lnc7(am, v, V, q).numpy() - np.log(D.c8)).max() > 1e-3


def num_grad(f, v, h=1e-6):
    g = np.zeros(7)
    for i in range(7):
        e = np.zeros(7)
        e[i] = h
        g[i] = (float(f(torch.as_tensor(v + e))) - float(f(torch.as_tensor(v - e)))) / (2 * h)
    return g


def auto_grad(f, v):
    t = torch.as_tensor(v).clone().requires_grad_(True)
    f(t).backward()
    return t.grad.numpy()


def test_gradient_autograd_equals_central_differences_all_seven():
    D, V, q = make_view(200, seed=6, theta6=TH6)
    c, m = x0_c_m(V)
    f = lambda t: r_loss_q(am, t, V, q, 1e-3, c, m)
    for s in range(3):
        v = rand7(20 + s, 0.4).numpy()
        a, n = auto_grad(f, v), num_grad(f, v)
        assert np.abs(a - n).max() / max(np.abs(n).max(), 1e-12) <= 1e-6
        assert abs(a[6]) > 1e-8                                          # градиент по θ_q не нулевой


def test_mutation_detach_of_theta_q_caught_by_gradient_check():
    """Мутант (на лету): θ_q отсоединён от графа — численный градиент по 7-й координате расходится с autograd."""
    D, V, q = make_view(200, seed=6, theta6=TH6)
    c, m = x0_c_m(V)
    orig = am.forward_q

    def detached(v, Vv, qq):
        return orig(torch.cat([v[:6], v[6:].detach()]), Vv, qq)
    f = lambda t: r_loss_q(am, t, V, q, 1e-3, c, m)
    v = rand7(30, 0.4).numpy()
    assert abs(auto_grad(f, v)[6] - num_grad(f, v)[6]) <= 1e-6 * max(abs(num_grad(f, v)[6]), 1e-12) + 1e-9
    am.forward_q = detached
    try:
        assert abs(auto_grad(f, v)[6] - num_grad(f, v)[6]) > 1e-4
    finally:
        am.forward_q = orig


def fit_both(n, seed, lam, theta6=None, q_sd=1.0, zero_q=False):
    D, V, q = make_view(n, seed=seed, theta6=theta6, q_sd=q_sd)
    if zero_q:
        q = torch.zeros_like(q)
    c, m = x0_c_m(V)
    return V, q, c, m, theta7(am.fit_q(V, q, lam, c, m)), RL.fit_r(V, "CK", lam, c, m, "R")[0]


@pytest.mark.parametrize("lam", [1e-3, 1e-2])
def test_q_zero_fit_matches_ck_up_to_optimizer_tolerance(lam):
    """M.G1b (решение дирижёра 18:25): q ≡ 0 ⇒ потеря S-AMX ≤ потери C-K + 1e-9·|потеря C-K|; max|θ₁…₆ − θ_CK| ≤ 1e-4; |θ_q| ≤ 1e-4.
    Боевые `am_model.fit_q` и `r_loss.fit_r` (C-K)."""
    V, q, c, m, t7, t6 = fit_both(300, 2, lam, TH6, zero_q=True)
    assert np.abs(t7[:6] - t6).max() <= 1e-4
    assert abs(t7[6]) <= 1e-4
    la = float(r_loss_q(am, torch.as_tensor(t7), V, q, lam, c, m))
    lb = float(RL.loss_r(torch.as_tensor(t6), V, "CK", lam, c, m, "R"))
    assert la <= lb + 1e-9 * abs(lb)


def test_q_zero_fit_differs_from_ck_if_q_enters_mutant_detected_by_variant():
    """Различающий тест: при q ≠ 0 подгонка отличается от C-K (иначе проверка q ≡ 0 тривиальна)."""
    D, V, q = make_view(400, seed=8, theta6=TH6)
    base = theta7(am.fit_q(V, torch.zeros_like(q), 1e-3, *x0_c_m(V)))
    # RV с влиянием q: истинный θ_q = 0,8 в обоих компонентах, шум малый
    v = torch.as_tensor([*TH6, 0.8], dtype=torch.float64)
    lnC = lnc7(am, v, V, q).numpy()
    rv = np.exp(RL.ln_f(torch.as_tensor(lnC), V).numpy()) * np.random.default_rng(9).gamma(200.0, 1 / 200.0, len(lnC))
    V.rv = torch.as_tensor(rv)
    c, m = x0_c_m(V)
    t = theta7(am.fit_q(V, q, 1e-5, c, m))
    assert abs(t[6] - 0.8) < 0.25 and abs(t[6]) > abs(base[6]) + 0.3


def test_bounds_gamma_unit_and_theta_q_pm3():
    """γ ∈ [0, 1], прочие и θ_q ∈ [−3, 3]. Истина вне границ: θ_q = 5 ⇒ θ̂_q = 3; γ = 1,4 ⇒ γ̂ ≤ 1."""
    D, V, q = make_view(500, seed=10, theta6=TH6)
    v = torch.as_tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 5.0], dtype=torch.float64)
    lnC = lnc7(am, v, V, q).numpy()
    V.rv = torch.as_tensor(np.exp(RL.ln_f(torch.as_tensor(lnC), V).numpy()) * np.random.default_rng(11).gamma(300.0, 1 / 300.0, len(lnC)))
    c, m = x0_c_m(V)
    t = theta7(am.fit_q(V, q, 1e-8, c, m))
    assert t[6] <= 3.0 + 1e-12 and (t[:2] >= -1e-12).all() and (t[:2] <= 1.0 + 1e-12).all() and (np.abs(t[2:6]) <= 3.0 + 1e-12).all()
    assert t[6] > 2.9                                                    # упёрлось в границу, а не осталось внутри


def test_penalty_covers_all_seven_parameters_including_theta_q():
    """Сильный штраф (λ = 1e3) ⇒ все 7 ≈ 0; мутант «штраф по первым 6» оставил бы θ_q свободным и большим."""
    D, V, q = make_view(500, seed=12, theta6=TH6, q_sd=1.0)
    v = torch.as_tensor([0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 1.5], dtype=torch.float64)
    lnC = lnc7(am, v, V, q).numpy()
    V.rv = torch.as_tensor(np.exp(RL.ln_f(torch.as_tensor(lnC), V).numpy()) * np.random.default_rng(13).gamma(300.0, 1 / 300.0, len(lnC)))
    c, m = x0_c_m(V)
    free = theta7(am.fit_q(V, q, 1e-6, c, m))
    pen = theta7(am.fit_q(V, q, 1e3, c, m))
    assert free[6] > 1.0 and np.abs(pen[6]) < 0.05 and np.abs(pen).max() < 0.05


def test_fit_returns_theta_with_seven_numbers_finite():
    V, q, c, m, t7, _ = fit_both(200, 14, 1e-3, TH6)
    assert t7.shape == (7,) and np.isfinite(t7).all()
