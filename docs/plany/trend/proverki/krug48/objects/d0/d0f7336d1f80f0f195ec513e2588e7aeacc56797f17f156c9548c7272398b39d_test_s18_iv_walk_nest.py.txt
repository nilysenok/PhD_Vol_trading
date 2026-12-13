"""IV-SYN, тестировщик: вложения прохода (S_IV_SPEC разд. 2; Y.G1): λ* = 0 ⇒ IV = IVC побитно; до включения все ряды ≡ F0 (lnr = 0) побитно; включение при |P| ≥ 630; θ ≡ 0 ⇔ λ* = 0."""
import numpy as np
import pytest

import test_s18_iv_walk_h as H

S = H.make()
S0 = H.make(seed=5, effect=0.0)       # без эффекта: правило чаще выбирает θ = 0
MONTHS = H.active_months(S)
RES = {k: H.run(S, k) for k in H.KINDS}


@pytest.mark.parametrize("kind", H.KINDS)
def test_before_activation_all_series_are_f0_bitwise(kind):
    df, a0 = RES[kind], MONTHS[0][0]
    assert not df["active"].to_numpy(bool)[:a0].any()
    assert (df["lnr"].to_numpy(float)[:a0] == 0.0).all()            # ln F/F0 = 0 ⇔ F = F0 побитно
    assert (df["guard"].to_numpy(bool)[:a0] == False).all()         # noqa: E712


def test_activation_is_first_month_with_630_closed_pairs():
    df = RES["IV"]
    first = int(np.flatnonzero(df["active"].to_numpy(bool))[0])
    assert first == MONTHS[0][0] and first >= 630
    prev = [a for a, _ in H.month_pos(S) if a < 630][-1]
    assert not bool(df["active"].iloc[prev])


@pytest.mark.parametrize("S_", [S, S0])
def test_lambda_zero_month_iv_equals_ivc_bitwise(S_):
    iv, ivc = H.run(S_, "IV"), H.run(S_, "IVC")
    n0 = 0
    for a, b in H.active_months(S_):
        if iv["lam"].iloc[a] == 0.0:
            n0 += 1
            assert np.array_equal(iv["lnr"].to_numpy(float)[a:b], ivc["lnr"].to_numpy(float)[a:b])
    assert n0 >= 1 or S_ is S


def test_theta_zero_iff_lambda_zero_except_ivf():
    for kind in ("IV", "IVL", "IVP"):
        df = RES[kind]
        th = [c for c in df.columns if c.startswith("theta_")]
        assert len(th) == H.K
        for a, _ in MONTHS:
            lam0 = df["lam"].iloc[a] == 0.0
            assert lam0 == bool((df[th].iloc[a].to_numpy(float) == 0.0).all())
    ivf = RES["IVF"]
    assert (ivf["lam"].to_numpy(float)[MONTHS[0][0]:] == 0.3).all()


def test_lambda_is_in_declared_grid():
    for kind in ("IV", "IVL", "IVP"):
        lam = RES[kind]["lam"].to_numpy(float)[MONTHS[0][0]:]
        assert set(np.round(lam, 12)) <= {0.0, 1.0, 0.3, 0.1}


def test_guard_and_umin_columns_and_no_guard_on_strong_synthetic():
    df = RES["IV"]
    assert "u_min" in df.columns and not df["guard"].to_numpy(bool).any()
    assert (df["u_min"].to_numpy(float)[MONTHS[0][0]:] > 0.25).all()


def test_ivc_has_no_slopes_and_a_is_inverse_mean_y():
    df = RES["IVC"]
    for a, _ in MONTHS:
        assert (df[[c for c in df.columns if c.startswith("theta_")]].iloc[a].to_numpy(float) == 0.0).all()
        assert abs(1.0 / (1.0 + df["a"].iloc[a]) - S["y"][:a].mean()) < 1e-12
