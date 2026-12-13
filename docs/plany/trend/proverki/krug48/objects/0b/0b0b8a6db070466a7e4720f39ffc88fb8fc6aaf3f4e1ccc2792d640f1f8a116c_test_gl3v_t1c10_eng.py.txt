"""T1 цикл 10: счёт — вложение в FINAL побитно (RS⁺ = RS⁻ = RV/2 и rkurt = 0), PIT прогнозов, известный ответ K1/E1; мутанты ловятся. Синтетика."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1c10 import c10_eng as E, c10_feat as F, c10_spec as S
from tests.gl3v_t1c10_helpers import equal_until, perturbed, synth


def _flat(p):  # RS⁺ = RS⁻ = RV/2, rkurt = 0
    return p.assign(rsv_pos=p["rv"] / 2, rsv_neg=p["rv"] / 2, rkurt=0.0)


@pytest.mark.parametrize("v", ["RS1", "Q1", "RSQ"])
def test_nesting_bitwise_in_final(v):
    p = synth()
    q = _flat(p)
    a = E.forecast22(p, *F.build22(p, "B0"), "dev")
    b = E.forecast22(q, *F.build22(q, v), "dev")
    assert len(a) == len(b) > 0 and np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy())


def test_zero_columns_are_dropped_and_get_exact_zero_coefficients():
    p = _flat(synth())
    f = E.forecast22(p, *F.build22(p, "RSQ"), "dev")
    assert all(c["b8"] == 0.0 and c["b9"] == 0.0 for c in f.attrs["coef"])
    assert E.kept(np.array([[1.0, 0.0], [2.0, 0.0]])).tolist() == [True, False]


def test_variant_with_signal_is_not_nested_and_gets_coefficient():
    p = synth(gamma_s=0.6)
    a = E.forecast22(p, *F.build22(p, "B0"), "dev")
    b = E.forecast22(p, *F.build22(p, "RS1"), "dev")
    assert not np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy())
    assert abs(b.attrs["coef"][-1]["b8"]) > 0.05  # знаковая доля действительно входит в прогноз


def test_forecasts_do_not_see_future_and_control_is_sensitive():
    p = synth()
    for v in ("RS1", "Q1"):
        a, b = (E.forecast22(x, *F.build22(x, v), "dev") for x in (p, perturbed(p, 2019)))
        assert equal_until(a, b, 2018) and not equal_until(a, b, 2020)


def test_mutant_training_with_test_year_is_caught(monkeypatch):
    from models_v2.gl3v.common import wf
    real = wf.split
    monkeypatch.setattr(wf, "split", lambda pr, y, *a: real(pr, y, *a)._replace(train=pr.index[pr["date"].dt.year <= y].to_numpy()))
    p = synth()
    a, b = (E.forecast22(x, *F.build22(x, "RS1"), "dev") for x in (p, perturbed(p, 2019)))
    assert not equal_until(a, b, 2018)


def test_training_pairs_are_years_before_y_minus_1():
    p = synth()
    X, ok = F.build22(p, "RS1")
    pr = data.pairs(p, S.H22)
    n = lambda y: int(((pr["date"].dt.year < y - 1).to_numpy() & ok[pr.index.to_numpy()]).sum())  # noqa: E731
    got = {c["step"]: c["n_train"] for c in E.forecast22(p, X, ok, "dev").attrs["coef"]}
    assert all(got[y] == n(y) for y in (2018, 2019, 2020, 2021))


def test_k1_adds_half_residual_variance_known_answer():
    p = synth()
    base = S.h5_spec("Cjfe")
    k1 = S.h5_spec("K1")
    a, b = E.forecast5(p, base, "dev"), E.forecast5(p, k1, "dev")
    np.testing.assert_allclose(b["lnf"] - a["lnf"], b["s2"] / 2, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a["s2"], b["s2"], rtol=1e-12)
    assert (b["s2"] > 0).all()


def test_sigma2_degrees_of_freedom_known_answer():
    res = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
    assert E.resid_var(res, 2) == pytest.approx((res ** 2).sum() / 4)


def test_e1_has_one_coefficient_for_w_and_m_and_is_sum_in_ln():
    p = synth()
    sp = S.h5_spec("E1")
    X, ok = E.x5(p, sp)
    X0, _ = E.x5(p, S.h5_spec("Cjfe"))
    assert X.shape[1] == X0.shape[1] - 1
    np.testing.assert_allclose(X[:, 1], X0[:, 1] + X0[:, 2], rtol=1e-12)


def test_h5_forecast_pit():
    p = synth()
    for n in ("Cjfe", "K1", "E1"):
        a, b = (E.forecast5(x, S.h5_spec(n), "dev") for x in (p, perturbed(p, 2019)))
        assert equal_until(a, b, 2018) and not equal_until(a, b, 2020)


def test_mutant_k1_full_variance_instead_of_half_is_caught():
    from tests.gl3v_t1c10_helpers import mutant
    p = synth()
    bad = mutant(E.forecast5, "lnf + s2 / 2 if sp.sig", "lnf + s2 if sp.sig")
    a, b = E.forecast5(p, S.h5_spec("Cjfe"), "dev"), bad(p, S.h5_spec("K1"), "dev")
    assert not np.allclose(b["lnf"] - a["lnf"], b["s2"] / 2, rtol=1e-9)


def test_mutant_sigma_without_degrees_of_freedom_is_caught():
    from tests.gl3v_t1c10_helpers import mutant
    bad = mutant(E.resid_var, "len(res) - n_par", "len(res)")
    res = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
    assert bad(res, 2) != E.resid_var(res, 2)


def test_real_dev_cjfe_equals_saved_s4_series_bitwise():
    """Движок h = 5 (без K1/E1) побитно равен сохранённому ряду S4 Cjfe (КЛ0, dev)."""
    path = S.OUT / "T1s4.Cjfe.KL0.dev.h5.parquet"
    if not path.exists():
        pytest.skip("ряда S4 нет")
    from models_v2.gl3v.t1s import s_calc
    mine = E.series5(s_calc.panel("dev"), S.h5_spec("Cjfe"), "dev")
    old = pd.read_parquet(path)
    old["date"] = pd.to_datetime(old["date"])
    m = mine.merge(old, on=["date", "ticker"], suffixes=("", "_o"))
    assert len(m) == len(mine) == len(old) and np.array_equal(m["f"].to_numpy(), m["f_o"].to_numpy())


def test_param_counts():
    assert S.n_params5(S.h5_spec("Cjfe"), "KL0") == 4 + 17 and S.n_params5(S.h5_spec("K1"), "KL0") == 4 + 17 + 1
    assert S.n_params5(S.h5_spec("E1"), "KL1") == 3 + 17 + 1 and S.n_params22("J1a", "KL0") == 21
