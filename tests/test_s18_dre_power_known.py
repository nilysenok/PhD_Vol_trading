"""KT, G1–G3: известный ответ на синтетике — полуширина HAC, мощность нормального приближения, n для 0,80, колонки/маски/контексты, моделирование, правило «наименьшее кратное 50».
Оракулы — на math/numpy (`s18_dre_power_helpers`), без кода под тестом. Мутанты: знак, 0,03 → 0,3, база процента, z одно-/двусторонний, кратность 50, σ по всем датам."""
import math

import numpy as np
import pytest

import s18_dre_power_helpers as H

P, S = H.P, H.S
Z95, Z80 = H.Phiinv(0.95), H.Phiinv(0.80)


def test_oracles_are_sane():
    assert abs(Z95 - 1.6448536269514722) < 1e-9 and abs(Z80 - 0.8416212335729143) < 1e-9
    d = np.random.default_rng(0).standard_normal(300)
    s, lag = H.nw_var(d)
    assert lag == S.nw_lag(300) and abs(math.sqrt(s) - S.sigma_lr(d, lag)) < 1e-12


def test_hw_known_answer_and_scaling_in_n():
    assert abs(P.hw(1.0, 100, 1.0) - 100 * Z95 / 10) < 1e-9 and abs(P.hw(1.0, 100, 1.0) - 16.4485362695) < 1e-9
    assert abs(P.hw(0.02, 400, 0.25) - 100 * Z95 * 0.02 / 20 / 0.25) < 1e-12
    assert abs(P.hw(0.7, 400, 0.3) / P.hw(0.7, 1600, 0.3) - 2.0) < 1e-12                 # 1/√n
    assert P.hw(1.0, 100, 2.0) < P.hw(1.0, 100, 1.0)                                       # деление на уровень базы Q, а не умножение


@pytest.mark.parametrize("mu,sig,n,a,s", [(0.01, 0.2, 400, 0.05, 1), (0.0, 0.3, 100, 0.025, 1), (0.02, 0.1, 50, 0.05, 1), (-0.03, 0.5, 900, 0.05, -1), (0.5, 1.0, 100, 0.025, 1)])
def test_power_an_equals_normal_formula(mu, sig, n, a, s):
    want = H.Phi(s * mu * math.sqrt(n) / sig - H.Phiinv(1 - a))
    assert abs(P.power_an(mu, sig, n, a, s) - want) < 1e-9


def test_power_an_size_mirror_and_one_sided():
    assert abs(P.power_an(0.0, 0.3, 100, 0.05) - 0.05) < 1e-9 and abs(P.power_an(0.0, 0.3, 100, 0.025, -1) - 0.025) < 1e-9     # при нулевом эффекте — размер, односторонний (не α/2)
    assert abs(P.power_an(0.1, 0.5, 200, 0.05, 1) - P.power_an(-0.1, 0.5, 200, 0.05, -1)) < 1e-12                               # знак s зеркалит эффект
    assert P.power_an(-0.1, 0.5, 200, 0.05, 1) < 0.05 < P.power_an(0.1, 0.5, 200, 0.05, 1)                                       # неверный знак — мощность ниже размера
    assert abs(P.power_an(0.1, 1.0, 100, 0.05) - H.Phi(1.0 - Z95)) < 1e-9                                                        # z = 1: Φ(1 − 1,6449) = 0,2595
    assert abs(P.power_an(0.1, 1.0, 100, 0.05) - 0.2595) < 5e-4


def test_n_req_known_answer_and_power_threshold_080():
    assert P.n_req(1.0, 10.0, 0.05) == math.ceil(((Z95 + Z80) * 10.0) ** 2) == 619                       # (1,6449 + 0,8416)² · 100 = 618,2
    assert P.n_req(-1.0, 10.0, 0.05, -1) == 619 and P.n_req(0.5, 10.0, 0.025) == math.ceil(((H.Phiinv(0.975) + Z80) * 20.0) ** 2)
    assert math.isnan(P.n_req(-1.0, 10.0, 0.05)) and math.isnan(P.n_req(1.0, 10.0, 0.05, -1)) and math.isnan(P.n_req(0.0, 10.0, 0.05))   # эффект не в той стороне — n не существует
    for mu, sig, a in ((0.3, 1.7, 0.05), (0.01, 0.2, 0.025)):
        n = int(P.n_req(mu, sig, a))
        assert P.power_an(mu, sig, n, a) >= 0.80 > P.power_an(mu, sig, n - 1, a)                          # наименьшее n с мощностью ≥ 0,80


def test_pvals_known_and_zero_se():
    p = P.pvals(np.array([0.0, 1.96, -1.96, 1.0]), np.array([1.0, 1.0, 1.0, 0.0]), 0.0)
    assert abs(p[0] - 0.5) < 1e-12 and abs(p[1] - (1 - H.Phi(1.96))) < 1e-12 and p[2] > 0.97 and p[3] == 1.0
    assert abs(P.pvals(np.array([-1.96]), np.array([1.0]), 0.0, -1)[0] - (1 - H.Phi(1.96))) < 1e-12        # s = −1: малое p при отрицательной средней
    assert abs(P.pvals(np.array([0.3]), np.array([0.5]), 0.7)[0] - (1 - H.Phi(2.0))) < 1e-12              # сдвиг μ входит в z


def test_columns_known_answer_signs_threshold_and_bases():
    L = {P.W9: np.array([4.0, 6.0]), P.DRE: np.array([3.0, 7.0]), P.DRR: np.array([5.0, 5.0]), "K2": np.array([10.0, 20.0]), "K3": np.array([30.0, 10.0])}
    c, b = P.columns(L)
    np.testing.assert_allclose(c["H1"], [1.0, -1.0])                                                       # плюс — DRe лучше
    np.testing.assert_allclose(c["H2"], [2.0, -2.0])
    np.testing.assert_allclose(c["GK2"], [1.0 - 0.3, -1.0 - 0.6])
    np.testing.assert_allclose(c["GK3"], [1.0 - 0.9, -1.0 - 0.3])
    np.testing.assert_allclose(c["Gavg"], [1.0 - 0.03 * 20, -1.0 - 0.03 * 15])
    np.testing.assert_allclose(b["H1"], L[P.W9])
    np.testing.assert_allclose(b["H2"], L[P.DRR])
    np.testing.assert_allclose(b["GK2"], L["K2"])
    np.testing.assert_allclose(b["Gavg"], [20.0, 15.0])
    assert P.THR == 0.03


def test_masks_known_answer():
    t = H.tp2198()
    tp = type(t)([t[0], t[1], t[2], P.DAY, t[4], t[5]])                       # 24.02.2022 — четвёртая дата
    act = np.array([0, 0, 1, 1, 1, 1], bool)
    m = P.masks(tp, act)
    assert m["act"].tolist() == act.tolist() and m["all"].tolist() == [True] * 6
    assert m["act_noday"].tolist() == [False, False, True, False, True, True] and m["all_noday"].tolist() == [True, True, True, False, True, True]


def test_ctx_sigma_level_and_active_only_not_all_dates():
    L, tp, act = H.syn_series()
    c, base = H.columns_oracle(L)
    mk = P.masks(tp, act)
    cx_act, cx_all = P.Ctx(c, base, mk["act"]), P.Ctx(c, base, mk["all"])
    n = int(act.sum())
    assert cx_act.n == n == 1549 and cx_act.lag == S.nw_lag(n) and cx_all.n == 2198
    for k in P.COLS:
        s2, lag = H.nw_var(c[k][act])
        assert abs(cx_act.sig[k] - math.sqrt(s2)) < 1e-12 and lag == cx_act.lag                           # σ — по активным датам
        assert abs(cx_act.q[k] - base[k][act].mean()) < 1e-12                                              # уровень базы — по активным датам
        assert abs(cx_act.cc[k].mean()) < 1e-12
    assert abs(cx_act.sig["H1"] - cx_all.sig["H1"]) > 1e-4                                                 # на разных выборках σ различаются (иначе тест слеп к подмене выборки)
    assert abs(cx_act.qmax - max(cx_act.q["GK2"], cx_act.q["GK3"])) < 1e-15 and cx_act.q["GK3"] > cx_act.q["GK2"]


def test_ctx_mu_sign_and_A_formula():
    L, tp, act = H.syn_series()
    c, base = H.columns_oracle(L)
    cx = P.Ctx(c, base, P.masks(tp, act)["act"])
    assert abs(cx.mu("H1", -0.885) - 0.00885 * cx.q["H1"]) < 1e-15                                         # Δ % отрицательный (DRe лучше) → сдвиг разности положительный
    assert abs(cx.mu("Gavg", A=0.85) - (0.0085 - 0.03) * cx.q["Gavg"]) < 1e-15 and cx.mu("Gavg", A=0.85) < 0 < cx.mu("Gavg", A=4.0)
    assert abs(cx.mu("GK2", A=3.0)) < 1e-15                                                                 # A = 3 п.п. = порог: сдвиг нулевой


def test_claims_structure_known_answer():
    L, tp, act = H.syn_series()
    c, base = H.columns_oracle(L)
    cl = P.claims(P.Ctx(c, base, P.masks(tp, act)["act"]))
    assert len(cl) == 3 + 6 + 12 + 2 + 2 == 25
    g = {(x[0], x[4], x[3]): x for x in cl}
    assert g[("H1", "decl", 0.05)][2] == 1 and g[("H2", "half", 0.025)][2] == 1 and g[("H2", "zero", 0.05)][2] == 1
    assert g[("Gminus_avg", "A0.85", 0.05)][2] == -1 and g[("Gminus_avg", "A3", 0.05)][2] == -1                 # «цель не достигнута» — отрицательное направление, средняя D̄
    assert g[("Gminus_K2", "A0.85", 0.025)][2] == -1 and g[("Gplus_K3", "A4", 0.025)][2] == 1 and g[("Gplus_K2", "A5", 0.05)][2] == 1
    assert {x[3] for x in cl if x[0].startswith("Gplus")} == {0.025, 0.05} and {x[3] for x in cl if x[0] == "H1"} == {0.05}
    assert g[("Gminus_avg", "A0.85", 0.05)][1] == "Gavg" and g[("Gminus_K2", "A0.85", 0.025)][1] == "GK2"


def test_sb_idx_equals_stat_idx_when_m_eq_N_and_block_structure():
    np.testing.assert_array_equal(P.sb_idx(300, 300, R=50, seed=5), S.stat_idx(300, 50, S.MEAN_BLOCK, 5))
    a = P.sb_idx(400, 250, R=200, seed=7)
    assert a.shape == (200, 250) and a.min() >= 0 and a.max() < 400 and (a == P.sb_idx(400, 250, R=200, seed=7)).all() and not (a == P.sb_idx(400, 250, R=200, seed=8)).all()
    cont = (a[:, 1:] == (a[:, :-1] + 1) % 400).mean()
    assert abs(cont - (1 - 1 / 20 + 1 / 20 / 400)) < 0.01                                                   # средний блок 20


def test_sim_coverage_size_and_power_iid_known_answer():
    x = np.random.default_rng(11).standard_normal(3000)
    cc = {k: x - x.mean() for k in P.COLS}
    n = 400
    r = P.sim(cc, n, ("H1",))
    m0, se = r["H1"]
    assert 0.86 <= float((np.abs(m0) <= Z95 * se).mean()) <= 0.93                                           # 90 % HAC-интервал покрывает
    assert abs(float((P.pvals(m0, se, 0.0) < 0.05).mean()) - 0.05) < 0.02                                   # размер при нулевом эффекте
    mu = (Z95 + Z80) / math.sqrt(n)                                                                         # аналитическая мощность 0,80 при σ = 1
    for s in (1, -1):
        rej = float((P.pvals(m0, se, s * mu, s) < 0.05).mean())
        assert abs(rej - 0.80) < 0.05, (s, rej)


def test_search_rule_smallest_multiple_of_50_known_data():
    r = np.random.default_rng(5)
    L = {P.DRE: np.ones(2000), P.W9: np.ones(2000), P.DRR: np.ones(2000), "K2": np.ones(2000), "K3": np.ones(2000)}
    d = 0.1 * r.standard_normal(2000)
    c = {k: d.copy() for k in P.COLS}
    base = {k: np.ones(2000) for k in P.COLS}
    cx = P.Ctx(c, base, np.ones(2000, bool))
    mu = cx.mu("Gavg", A=P.A_RULE)                                                                           # (0,0085 − 0,03)·1 < 0
    na, ns, pw = P._search(cx, "Gavg", -1, 0.05, mu)
    an = math.ceil(((Z95 + Z80) * cx.sig["Gavg"] / abs(mu)) ** 2)
    assert na == an and ns % 50 == 0 and ns >= math.ceil(an / 50) * 50 and pw >= 0.80
    if ns - 50 >= math.ceil(an / 50) * 50:                                                                   # предыдущее кратное 50 — мощность моделированием < 0,80
        r2 = P.sim(cx.cc, ns - 50, ("Gavg",))
        assert float((P.pvals(*r2["Gavg"], mu, -1) < 0.05).mean()) < 0.80
    assert P.STEP == 50 and P.POW == 0.80 and P.A_RULE == 0.85
