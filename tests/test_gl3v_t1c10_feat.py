"""T1 цикл 10: регрессоры RS1/Q1/J1, PIT, проверка входа; мутанты (подмена функций модуля) ловятся. Синтетика, реальные данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c10 import c10_feat as F
from tests.gl3v_t1c10_helpers import synth


def test_b0_is_final_matrix_and_variants_extend_it():
    p = synth(500)
    X0, ok0 = feat.build(p, F.CFG)
    for v, k in (("B0", 0), ("RS1", 1), ("Q1", 1), ("RSQ", 2)):
        X, ok = F.build22(p, v)
        assert X.shape == (len(p), X0.shape[1] + k) and (ok == ok0).all()
        np.testing.assert_array_equal(X[:, :X0.shape[1]], X0)
    assert F.build22(p, "J1a")[0].shape[1] == 4 and F.build22(p, "J1b")[0].shape[1] == 4
    with pytest.raises(ValueError):
        F.build22(p, "zzz")


def test_share_known_answer_and_zero_at_equal_halves_and_d4():
    p = pd.DataFrame({"rsv_pos": [3.0, 1.0, 2.0, 0.0], "rsv_neg": [1.0, 3.0, 2.0, 0.0]})
    np.testing.assert_allclose(F.share_signed(p), [0.5, -0.5, 0.0, 0.0])  # RS⁺ + RS⁻ = 0 → 0 (Д4)


def test_q_column_is_ln_rv_d_times_sqrt_rkurt_known_answer():
    p = synth(400)
    X0, _ = feat.build(p, F.CFG)
    q = F.build22(p, "Q1")[0][:, -1]
    np.testing.assert_allclose(q, X0[:, 0] * np.sqrt(p["rkurt"].to_numpy()), rtol=1e-14)
    s = F.build22(p, "RS1")[0][:, -1]
    np.testing.assert_allclose(s, (p["rsv_pos"] - p["rsv_neg"]) / p["rv"], rtol=1e-12)


def test_jump_share_known_answer():
    p = synth(300)
    jm = F.jump_share_m(p)
    A = p[p["ticker"] == "B"].reset_index(drop=True)
    ix = np.where(p["ticker"].to_numpy() == "B")[0]
    s = feat.rv_pos(A)[0].to_numpy() if hasattr(feat.rv_pos(A)[0], "to_numpy") else np.asarray(feat.rv_pos(A)[0])
    for i in (21, 100, 299):
        np.testing.assert_allclose(jm[ix[i]], A["jump"].iloc[i - 21:i + 1].sum() / s[i - 21:i + 1].sum(), rtol=1e-12)
    assert np.isnan(jm[ix[20]])


def _pit(fn, col) -> bool:
    """Изменение значений дня d + 1 не меняет столбец на строке d."""
    p = synth(600)
    q = p.copy()
    row = np.where(p["ticker"].to_numpy() == "A")[0][400]
    for c, k in (("rsv_pos", 7.0), ("rsv_neg", 3.0), ("rkurt", 0.5), ("jump", 7.0), ("rv", 7.0)):  # разные множители: доля s меняется
        q.loc[row + 1, c] = q.loc[row + 1, c] * k
    return bool(np.array_equal(fn(p)[row], fn(q)[row], equal_nan=True))


@pytest.mark.parametrize("v", ["RS1", "Q1", "RSQ", "J1a", "J1b"])
def test_every_variant_row_d_does_not_see_d_plus_1(v):
    assert _pit(lambda p: F.build22(p, v)[0], v)


def test_mutant_share_of_next_day_is_caught(monkeypatch):
    real = F.share_signed
    monkeypatch.setattr(F, "share_signed", lambda p: pd.Series(real(p)).groupby(p["ticker"].to_numpy()).shift(-1).fillna(0.0).to_numpy())
    assert not _pit(lambda p: F.build22(p, "RS1")[0], "RS1")


def test_mutant_rkurt_whole_sample_normalisation_is_caught(monkeypatch):
    monkeypatch.setattr(F, "sqrt_kurt", lambda p: np.sqrt(p["rkurt"].to_numpy() / p["rkurt"].mean()))
    assert not _pit(lambda p: F.build22(p, "Q1")[0], "Q1")  # среднее по всей выборке видит день d + 1


def test_mutant_jump_window_with_next_day_is_caught(monkeypatch):
    real = F.jump_share_m
    monkeypatch.setattr(F, "jump_share_m", lambda p, w=22: pd.Series(real(p, w)).groupby(p["ticker"].to_numpy()).shift(-1).to_numpy())
    assert not _pit(lambda p: F.build22(p, "J1b")[0], "J1b")


def _raw(n=50):
    rng = np.random.default_rng(3)
    rv = np.exp(rng.normal(-6, 0.3, n))
    s = rng.uniform(0.1, 0.9, n)
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "ticker": "A", "rv": rv, "rsv_pos": rv * s, "rsv_neg": rv * (1 - s), "rkurt": rng.uniform(0.05, 0.9, n)})


def test_check_inputs_passes_honest_and_refuses_each_violation():
    r = _raw()
    assert F.check_inputs(r)["n_rv_le0"] == 0
    for col, val in (("rsv_pos", 1e-3), ("rv", -1.0), ("rkurt", 0.0), ("rkurt", 1.5), ("rsv_neg", np.nan)):
        bad = r.copy()
        bad.loc[7, col] = val
        with pytest.raises(F.InputError):
            F.check_inputs(bad)


def test_check_inputs_catches_panel_filled_by_median():
    r = _raw()
    pan = r.copy()
    pan.loc[5, "rkurt"] = 0.5  # заполнение панели изменило значение
    with pytest.raises(F.InputError):
        F.check_inputs(r, pan)
    assert F.check_inputs(r, r.copy())["n_panel_changed"] == 0
