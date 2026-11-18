"""W13-GT, тестировщик: ядро `wgt_core` (гейты P1, P2, P5, P6, P10). Независимый оракул — `H.ref_chain` (CARD.md разд. 2) и ручные числа. Seeds — 93400–93499.
Имена для `-k`: deriv, sign, issued, eta_alpha, known, finite."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import s18_wgt_helpers as H

K = H.K


def _data(n=500, seed=93420):
    rng = np.random.default_rng(seed)
    B = np.exp(rng.normal(0, 0.3, n))
    C = B * np.exp(rng.normal(0, 0.2, n))
    pi = rng.uniform(0.05, 0.95, n)
    on = rng.random(n) < 0.25
    kap = np.where(on, rng.uniform(0.05, 0.3, n), 0.0)
    Z = np.exp(0.5 * rng.standard_normal(n) - 0.125) * np.where(rng.random(n) < 0.01, 30.0, 1.0)
    F = H.issue_ind(B, C, pi, kap, on)[1]
    return B, C, pi, kap, on, F * Z, F


def test_deriv_issue_equals_independent_formula_and_ends_bitwise():
    B, C, pi, kap, on, Y, F = _data()
    X, F2 = K.issue(B, C, pi, kap, on)
    assert np.allclose(F2, F, rtol=1e-13, atol=0) and np.allclose(X, H.issue_ind(B, C, pi, kap, on)[0], rtol=1e-13, atol=0)
    assert (K.issue(B, C, np.zeros(len(B)), kap, on)[0] == B).all() and (K.issue(B, C, np.ones(len(B)), kap, on)[0] == C).all()
    assert (K.issue(B, C, pi, kap, np.zeros(len(B), bool))[1] == K.issue(B, C, pi, kap, on)[0]).all(), "без on F = X побитно"


def test_deriv_issue_delegates_to_combine_for_exact_ends(monkeypatch):
    """Концы π = 0 и 1 побитно даёт `combine` (на части libm exp(ln x) ≠ x): выпуск обязан идти через него, не через собственную формулу."""
    monkeypatch.setattr(K, "combine", lambda B, C, pi: np.full(np.shape(B), 7.0))
    X, F = K.issue(np.ones(3), np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3, bool))
    assert (X == 7.0).all() and (F == 7.0).all()


def test_deriv_signal_g_equals_numeric_derivative_and_logit_form():
    B, C, pi, kap, on, Y, F = _data()
    g = K.signal_g(Y, F, B, C)
    ell = lambda p: H.ell(Y, H.issue_ind(B, C, p, kap, on)[1])
    h = 1e-6
    num = (ell(pi + h) - ell(pi - h)) / (2 * h)
    sc = np.max(np.abs(g))
    assert np.max(np.abs(num - g)) / sc < 1e-6
    numl = (ell(expit(logit(pi) + h)) - ell(expit(logit(pi) - h))) / (2 * h)
    assert np.max(np.abs(numl - pi * (1 - pi) * g)) / sc < 1e-6
    assert np.max(np.abs(num - pi * (1 - pi) * g)) / sc > 1e-3, "мутант «с множителем π(1−π)» должен быть отличим"
    assert (np.sign(g) == np.sign((1 - Y / F) * (np.log(C) - np.log(B)))).all()
    assert np.max(np.abs(num - K.signal_g(Y, H.issue_ind(B, C, pi, 0 * kap, on)[1], B, C))) / sc > 1e-6, "без κ в F_j сигнал иной"


def _two_days(Yj, eta, a=0.0):
    d = pd.bdate_range("2020-01-01", periods=4).to_numpy("datetime64[ns]")
    tp = np.append(d[1:], np.datetime64("2020-01-07", "ns"))
    n = 4
    m = dict(Y=np.array([Yj, 1.0, 1.0, 1.0]), B=np.ones(n), C=np.full(n, np.e), s=np.zeros(n, int), d=d, tp=tp, kappa=np.zeros(n), on=np.zeros(n, bool), eta=np.full(n, eta), a0=np.full(n, a), a1=np.full(n, a))
    return m


@pytest.mark.parametrize("ratio,up", [(3.0, True), (0.2, False)])
def test_sign_step_moves_pi_down_the_loss_of_the_pair(ratio, up):
    """Y/F > 1 и C > B ⇒ g < 0 ⇒ π растёт; Y/F < 1 ⇒ π падает; ℓ пары в первом порядке уменьшается."""
    F0 = np.exp(0.5)
    m = _two_days(ratio * F0, 0.05)
    o = H.call(K, m)
    assert o["pi"][0] == 0.5 and (o["pi"][1] > 0.5) == up and o["g"][0] != 0
    g = (1 - ratio) * 1.0
    assert abs(o["g"][0] - g) < 1e-12 and abs(o["step"][1] + 0.05 * g) < 1e-15
    assert abs(logit(o["pi"][1]) + 0.05 * g) < 1e-12, "Δλ = −η·g без множителя π(1−π)"
    Fn = np.exp(o["pi"][1])
    assert H.ell(m["Y"][0], Fn) < H.ell(m["Y"][0], F0)


def test_known_three_pairs_two_chains_and_kappa_in_issued_F():
    """Ручной расчёт (CARD разд. 2.2–2.3): η = 2, α = 0,1, κ_0 = 0,3 при on_0; пара состояния 1 меняет только цепочку 1."""
    e, al, k0 = 2.0, 0.1, 0.3
    d = pd.bdate_range("2020-01-01", periods=4).to_numpy("datetime64[ns]")
    tp = np.append(d[1:], np.datetime64("2020-01-07", "ns"))
    Y, s = np.array([1.2, 0.7, 2.0, 1.0]), np.array([0, 1, 0, 1])
    kap, on = np.array([k0, 0, 0, 0.0]), np.array([True, False, False, False])
    o = K.pass_(Y, np.ones(4), np.full(4, np.e), s, d, tp, kap, on, np.full(4, e), np.full(4, al), np.full(4, al))
    mix = lambda lg: float(logit((1 - al) * expit(lg) + al / 2))
    F0 = np.exp(0.5 + k0)
    l0 = mix(-e * (1 - Y[0] / F0))
    F1, F2 = np.exp(0.5), np.exp(expit(l0))
    l1, l0b = mix(-e * (1 - Y[1] / F1)), mix(l0 - e * (1 - Y[2] / F2))
    want0, want1 = [0.5, expit(l0), expit(l0), expit(l0b)], [0.5, 0.5, expit(l1), expit(l1)]
    assert np.allclose(o["pi0"], want0, atol=1e-15, rtol=0) and np.allclose(o["pi1"], want1, atol=1e-15, rtol=0)
    assert np.allclose(o["F_issued"], [F0, F1, F2, np.exp(expit(l1))], rtol=1e-14)
    assert o["pi0"][2] == o["pi0"][1] and o["pi1"][2] != o["pi1"][1], "пара 1 (состояние 1) не трогает цепочку 0"
    assert o["pi0"][3] != o["pi0"][2] and o["pi1"][3] == o["pi1"][2], "пара 2 (состояние 0) не трогает цепочку 1"
    assert abs(o["g"][0] - (1 - Y[0] / F0)) < 1e-14, "g пары 0 — по F с κ (выпущенный F_j)"
    assert list(o["n_new"]) == [0, 1, 1, 1]


@pytest.mark.parametrize("signal", ["g", "dl"])
@pytest.mark.parametrize("seed", [93430, 93431, 93432])
def test_issued_pass_equals_independent_chain_all_outputs(signal, seed):
    m = H.mini(seed=seed)
    o = H.call(K, m, signal)
    r = H.ref_chain(signal=signal, **{k: m[k] for k in ("Y", "B", "C", "s", "d", "tp", "kappa", "on", "eta", "a0", "a1")})
    for k in ("pi", "pi0", "pi1", "g", "step", "F_issued"):
        assert H.close(o[k], r[k]), (signal, seed, k)
    assert (o["n_new"] == r["n_new"]).all() and (o["F_issued"] == o["F"]).all() or H.close(o["F_issued"], o["F"], 1e-12)
    assert 5 <= int((o["n_new"] > 0).sum())


def test_issued_signal_is_not_recomputed_with_todays_pi():
    m = H.mini(seed=93433)
    o = H.call(K, m)
    closed = np.flatnonzero(~np.isnan(o["g"]))
    assert len(closed) > 40
    cur = K.signal_g(m["Y"], K.issue(m["B"], m["C"], o["pi"][-1], m["kappa"], m["on"])[1], m["B"], m["C"])
    assert np.max(np.abs(o["g"][closed] - cur[closed])) > 1e-3, "нетривиально: пересчёт по сегодняшнему π даёт иное"
    iss = K.signal_g(m["Y"], o["F_issued"], m["B"], m["C"])
    assert (o["g"][closed] == iss[closed]).all()
    pi_all = np.where(m["s"] == 0, o["pi0"][-1], o["pi1"][-1])
    cur2 = K.signal_g(m["Y"], K.issue(m["B"], m["C"], pi_all, m["kappa"], m["on"])[1], m["B"], m["C"])
    assert np.max(np.abs(o["g"][closed] - cur2[closed])) > 1e-3


def test_issued_pair_with_j_ge_i_is_refused():
    m = H.mini(seed=93434)
    for tp in (m["d"], m["d"] - np.timedelta64(1, "D")):
        with pytest.raises(SystemExit):
            H.call(K, m, tp=tp)


def test_eta_alpha_passed_through_bitwise_and_from_control():
    m = H.mini(seed=93435)
    o = H.call(K, m)
    for k in ("eta", "a0", "a1"):
        assert np.array_equal(o[k], m[k], equal_nan=True)
    m2 = dict(m, eta=np.full(len(m["Y"]), np.nan))
    o2 = H.call(K, m2)
    assert np.allclose(o2["pi"], 0.5, atol=1e-15) and (o2["step"] == 0).all() and np.isnan(o2["eta"]).all(), "η не определён ⇒ шаг 0"
    w, c, og = H.world("a", 93436)
    from models_v2.s15 import de_e1_state as E1
    i = H.inp()
    e1 = E1.run(w["Y"], w["Bt"], w["Ct"], i["s"], i["d"], i["tp"])
    for k in ("eta", "a0", "a1"):
        assert np.array_equal(c[k], e1[k], equal_nan=True) and np.array_equal(og[k], e1[k], equal_nan=True), k


def test_eta_alpha_do_not_come_from_gt_own_signal():
    """Другие g не меняют переданные η, α (мутанты «η = 1/медиана|g|», «α из контрфактических проходов GT»)."""
    m = H.mini(seed=93437)
    a = H.call(K, m)
    b = H.call(K, m, Y=m["Y"] * np.where(np.arange(len(m["Y"])) % 3 == 0, 5.0, 1.0))
    for k in ("eta", "a0", "a1"):
        assert np.array_equal(a[k], b[k], equal_nan=True) and np.array_equal(a[k], m[k], equal_nan=True)
    assert not H.close(a["pi"], b["pi"])


@pytest.mark.parametrize("ratio", [1e8, 1e-8, 1e4])
def test_finite_injected_large_errors_keep_pi_in_bounds(ratio):
    m = H.mini(seed=93438)
    n = len(m["Y"])
    Y = m["Y"].copy()
    F = H.call(K, m)["F_issued"]
    for j in (5, 20, 33):
        Y[j] = F[j] * ratio
    o = H.call(K, m, Y=Y, eta=np.full(n, 17.0), a0=np.full(n, 0.01), a1=np.full(n, 0.01))
    lg = logit(np.clip(np.column_stack([o["pi0"], o["pi1"]]), 1e-300, 1 - 1e-16))
    assert np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(lg).all()
    assert o["pi"].min() >= 0.005 - 1e-12 and o["pi"].max() <= 0.995 + 1e-12 and np.isfinite(o["g"][~np.isnan(o["g"])]).all()
    r = H.ref_chain(Y, m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], np.full(n, 17.0), np.full(n, 0.01), np.full(n, 0.01))
    assert H.close(o["pi"], r["pi"], 1e-9)


@pytest.mark.parametrize("name,bad", [("Y", np.nan), ("B", np.nan), ("C", np.nan), ("kappa", np.nan), ("Y", 0.0), ("B", -1.0), ("C", np.inf), ("Y", np.inf), ("kappa", np.inf)])
def test_finite_nonnumeric_input_refused_with_date(name, bad):
    m = H.mini(seed=93439)
    x = np.asarray(m[name], float).copy()
    x[7] = bad
    with pytest.raises(SystemExit) as e:
        H.call(K, m, **{name: x})
    assert str(m["d"][7])[:10] in str(e.value) and name in str(e.value)


def test_finite_zero_kappa_allowed_and_negative_kappa_allowed():
    m = H.mini(seed=93440)
    k = m["kappa"].copy()
    k[m["on"]] *= -1
    assert np.isfinite(H.call(K, m, kappa=k)["F"]).all()


def test_finite_nan_alpha_is_refused():
    m = H.mini(seed=93441)
    a = m["a0"].copy()
    a[10] = np.nan
    with pytest.raises(SystemExit):
        H.call(K, m, a0=a)


def test_real_rv_marker_refused_for_g_even_on_synthetic_values():
    m = H.mini(seed=93442)
    assert K.ALLOW_REAL_G[0] is False
    with pytest.raises(SystemExit):
        H.call(K, m, Y=m["Y"].view(K.RealRV))
    assert np.isfinite(H.call(K, m, "dl", Y=m["Y"].view(K.RealRV))["F"]).all(), "dl на реальной RV разрешён (воспроизведение контроля)"
    assert K.ALLOW_REAL_G[0] is False
