"""TA-CORE: вложения (S_TA_SPEC разд. 2; гейт C.G1; TA-M4, TA-M16).
a ≡ 1 ⇒ S-RCK побитно (π, X1_R, F) и `de_e1_state.run` (α); ветка «a = 1 ⇒ α»; S-TAC при ā ≡ 1, S-TAX при b ≡ 0, S-TAP при a^P := a — побитно."""
import numpy as np
import pytest

import test_s18_ta_core_h as H


@pytest.fixture(scope="module")
def real():
    inp = H.inp_real()
    r = H.rck()
    rv = r["rv"].to_numpy(float)
    one = dict(inp, a=np.ones(len(rv)))
    return inp, r, rv, one


def _eq(x, y):
    return np.array_equal(np.asarray(x, float), np.asarray(y, float), equal_nan=True)


@pytest.mark.parametrize("kind", ("TA1", "TA"))
def test_a_identically_one_equals_s_rck_bitwise_on_real_rv_c_g1_ta_m4(real, kind):
    """TA-M4: без ветки «a = 1 ⇒ α» 1 − (1 − α)¹ ≠ α в плавающей точке — π, X1, F перестают совпадать с `rck`."""
    inp, r, rv, one = real
    out = H.mod().series(kind, rv, inp=one)
    assert _eq(out["pi"], r["pi"]) and _eq(out["X1"], r["X1_R"]) and _eq(out["F"], r["F"]), kind


def test_alpha_by_days_equals_de_e1_state_run_at_a_one(real):
    from models_v2.s15 import de_e1_state as E1
    inp, r, rv, one = real
    ref = E1.run(rv, inp["M"], inp["C"], np.asarray(inp["s"], int), inp["d"], inp["t_plus"])
    out = H.mod().series("TA", rv, inp=one)
    assert _eq(out["alpha"][:, 0], ref["a0"]) and _eq(out["alpha"][:, 1], ref["a1"])
    assert _eq(out["pi"], ref["pi"])


def test_trap_is_real_formula_without_branch_differs_in_float():
    """Мутация TA-M4 физически возможна: для всей сетки 1 − (1 − α)¹ ≠ α (иначе тест ветки неразличим, № 184)."""
    assert all(1.0 - (1.0 - a) ** 1.0 != a for a in H.GRID)


def test_activity_acts_ta_differs_from_ta1_on_real_a(real):
    inp, r, rv, one = real
    ta = H.mod().series("TA", rv, inp=inp)
    assert not _eq(ta["pi"], r["pi"])


@pytest.fixture(scope="module")
def syn():
    inp = H.inp_real()
    y = H.synth_y()
    return inp, y, H.mod().series("TA1", y, inp=inp)


def test_ta_with_a_one_equals_ta1_on_synthetic_bitwise(syn):
    inp, y, base = syn
    out = H.mod().series("TA", y, inp=dict(inp, a=np.ones(len(y))))
    for k in ("pi", "X1", "F", "alpha"):
        assert _eq(out[k], base[k]), k


def test_tac_at_abar_one_equals_ta1_bitwise(syn):
    """ā ≡ 1 (все a = 1 ⇒ среднее ровно 1) ⇒ S-TAC = S-RCK побитно."""
    inp, y, base = syn
    out = H.mod().series("TAC", y, inp=dict(inp, a=np.ones(len(y))))
    for k in ("pi", "X1", "F", "alpha"):
        assert _eq(out[k], base[k]), k


def test_tax_at_b_zero_equals_ta1_bitwise_and_pi_branch(syn, monkeypatch):
    """b ≡ 0 (сетка из одной точки 0) ⇒ π̃ = π побитно (ветка b = 0: σ(logit π) ≠ π в плавающей точке); при ln a ≡ 0 и полной сетке — тот же π до 1e-15."""
    inp, y, base = syn
    m = H.mod()
    q0 = dict(inp, q=np.zeros(len(inp["q"])))
    near = m.series("TAX", y, inp=q0)  # (ничья по потере в пределах округления: b может быть ≠ 0, π̃ ≈ π)
    assert np.max(np.abs(np.asarray(near["pi"]) - base["pi"])) <= 1e-12
    monkeypatch.setattr(m, "BGRID", (0.0,))
    out = m.series("TAX", y, inp=inp)
    assert np.all(np.asarray(out["b"], float) == 0.0)
    for k in ("pi", "X1", "F"):
        assert _eq(out[k], base[k]), k


def test_tap_with_shift_zero_equals_ta_bitwise(syn):
    inp, y, base = syn
    ta = H.mod().series("TA", y, inp=inp)
    tap = H.mod().series("TAP", y, inp=dict(inp, ash=inp["a"].copy()))
    for k in ("pi", "X1", "F", "alpha"):
        assert _eq(tap[k], ta[k]), k


def test_ta_and_tap_with_different_clocks_differ_ta_m16(syn):
    """TA-M16: TA читает a, TAP — ash. Если бы ряд брал часы чужого вида, подмена одного источника не меняла бы нужный ряд."""
    inp, y, base = syn
    inp2 = dict(inp, ash=np.ones(len(y)))
    assert not _eq(H.mod().series("TA", y, inp=inp2)["pi"], H.mod().series("TAP", y, inp=inp2)["pi"])
    inp3 = dict(inp, a=np.ones(len(y)))
    assert _eq(H.mod().series("TAP", y, inp=inp3)["pi"], H.mod().series("TAP", y, inp=inp)["pi"])  # TAP не читает a
    assert _eq(H.mod().series("TA", y, inp=dict(inp, ash=np.ones(len(y))))["pi"], H.mod().series("TA", y, inp=inp)["pi"])  # TA не читает ash
