"""IV-DATA (S_IV_SPEC разд. 4, 11): схема и порядок дат = rck.parquet; F0 = rck.F побитно (IV-M5); φ = эталон разд. 4;
нефинитный признак — отказ (SystemExit), без ffill. Известные ответы — независимая сборка φ из источников в тесте."""
import numpy as np
import pandas as pd
import pytest

import test_s18_iv_data_h as H


@pytest.fixture(scope="module")
def src():
    return H.sources()


def test_schema_dates_and_order_equal_rck(src):
    d, P = H.phi()
    rck = src[0]
    assert P.shape == (2198, 4) and len(d) == 2198
    assert np.array_equal(d.to_numpy(), pd.DatetimeIndex(rck["d"]).to_numpy())
    assert d.is_monotonic_increasing and d.is_unique
    assert d[0] == pd.Timestamp("2018-01-03") and d[-1] == pd.Timestamp("2026-11-09")
    assert np.isfinite(P).all()


def test_f0_and_rv_equal_rck_bitwise_iv_m5(src):
    rv, F0 = H.mod().y_f0()
    rck = src[0]
    assert np.array_equal(np.asarray(F0, float), rck["F"].to_numpy()) and np.asarray(F0).dtype == np.float64
    assert np.array_equal(np.asarray(rv, float), rck["rv"].to_numpy())


def test_phi_equals_independent_reference_section4(src):
    _, P = H.phi()
    ref = H.reference(*src)
    assert np.array_equal(P[:, 1], ref[:, 1]) and np.array_equal(P[:, 2], ref[:, 2])   # π, g — копии столбцов
    assert np.allclose(P[:, 0], ref[:, 0], rtol=1e-12, atol=1e-13)                      # ln(F0/B_mix)
    assert np.allclose(P[:, 3], ref[:, 3], rtol=1e-12, atol=1e-13)                      # ln(RV_d/(c_m+p_m+u_m))
    assert set(np.unique(P[:, 2])) <= {0.0, 1.0} and ((P[:, 1] >= 0) & (P[:, 1] <= 1)).all()


def test_phi1_uses_f0_of_rck_not_other_column(src):
    """IV-M5: φ1 строится из F0 = rck.F; подмена на w5g.F (другая величина) меняет φ1."""
    _, P = H.phi()
    x = src[3].set_index("d")["M"].reindex(pd.DatetimeIndex(src[0]["d"])).to_numpy()
    wrong = np.log(src[1]["F"].to_numpy() / x)
    assert not np.allclose(P[:, 0], wrong, rtol=1e-9, atol=1e-12)


def test_deterministic_two_calls_and_returns_are_copies():
    d1, P1 = H.phi()
    P1[:] = 0.0
    d2, P2 = H.phi()
    d3, P3 = H.phi()
    assert np.array_equal(P2, P3) and np.abs(P2).sum() > 0


@pytest.mark.parametrize("src_name,col,bad", [("feat", "c_m", np.nan), ("feat", "rv", 0.0), ("rck", "pi", np.nan), ("rck", "F", np.nan), ("w5g", "gap", np.nan), ("w3", "M", np.nan)])
def test_nonfinite_feature_refuses_not_fills(monkeypatch, src, src_name, col, bad):
    """Нефинитный признак в дне выпуска — отказ с SystemExit; ffill/fillna запрещены (Д4)."""
    rck, w5, feat, x = (s.copy() for s in src)
    d = pd.DatetimeIndex(rck["d"])
    k = 700
    if src_name == "feat":
        feat.loc[d[k], col] = bad
    elif src_name == "rck":
        rck.loc[k, col] = bad
    elif src_name == "w5g":
        w5.loc[k, col] = bad
    else:
        x.loc[k, col] = bad
    H.Patched(monkeypatch, (rck, w5, feat, x))
    with pytest.raises(SystemExit):
        H.mod().phi_iv()
