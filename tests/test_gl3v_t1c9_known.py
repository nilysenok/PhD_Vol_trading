"""T1 цикл 9: известные ответы итерированного прогноза (AR(1): ρ^k·x), мутант «RV_{d+k} вместо прогноза», шаг рекурсии — сессия, шаг 1 = FINAL h1 побитно."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c9 import c9_iter as I, c9_spec as S
from tests.gl3v_t1c9_helpers import hand_model, lgv, synth

RHO = 0.9


def _world(n: int = 6, seed: int = 3):
    rng = np.random.default_rng(seed)
    buf = np.exp(rng.normal(-6, 0.5, (n, 22)))
    truth = np.exp(rng.normal(-6, 0.5, (n, 22)))
    tk = np.array(["A"] * n)
    jm = rng.normal(-20, 1, (n, 5))
    X1 = np.hstack([lgv(np.column_stack([buf[:, -1], buf[:, -5:].mean(1), buf.mean(1)])), jm])
    return buf, truth, tk, jm, X1


@pytest.mark.parametrize("steps", [1, 2, 5, 22])
def test_ar1_iterated_equals_rho_pow_k_times_x(steps):
    buf, _, tk, jm, X1 = _world()
    mod = hand_model(("A",), b=(RHO, 0, 0), icpt=0.0)
    got = I.recurse(mod, tk, X1, buf, jm, steps)
    np.testing.assert_allclose(got, RHO ** steps * np.log(buf[:, -1]), rtol=0, atol=1e-12)


def test_recursion_length_is_declared_22_equal_to_target_horizon():
    assert S.STEPS == S.H == 22  # длина 21 или 23 — не та цель

    buf, _, tk, jm, X1 = _world()
    mod = hand_model(("A",), b=(RHO, 0, 0), icpt=0.0)
    for bad in (21, 23):
        assert not np.allclose(I.recurse(mod, tk, X1, buf, jm, bad), I.recurse(mod, tk, X1, buf, jm, S.STEPS), atol=1e-6)


def test_two_steps_with_weekly_and_monthly_components_by_hand():
    buf, _, tk, jm, X1 = _world()
    b, a, cj = (0.4, 0.25, 0.15), 0.2, [0.01, -0.02, 0.0, 0.03, 0.0]
    mod = hand_model(("A",), b=b, jump=cj, icpt=a)
    ln1 = a + b[0] * np.log(buf[:, -1]) + b[1] * np.log(buf[:, -5:].mean(1)) + b[2] * np.log(buf.mean(1)) + jm @ np.array(cj)
    r1 = np.exp(ln1)
    w = (buf[:, -4:].sum(1) + r1) / 5
    m = (buf[:, -21:].sum(1) + r1) / 22
    ln2 = a + b[0] * ln1 + b[1] * np.log(w) + b[2] * np.log(m) + jm @ np.array(cj)
    np.testing.assert_allclose(I.recurse(mod, tk, X1, buf, jm, 2), ln2, rtol=0, atol=1e-12)


def test_mutant_actual_future_level_instead_of_forecast_is_caught():
    buf, truth, tk, jm, X1 = _world()
    mod = hand_model(("A",), b=(RHO, 0, 0), icpt=0.0)
    honest = I.recurse(mod, tk, X1, buf, jm, 2)
    mutant = I.recurse(mod, tk, X1, buf, jm, 2, lambda lnf, k: truth[:, k - 1])  # шаг k берёт RV_{d+k}
    assert not np.allclose(mutant, honest, atol=1e-6)
    np.testing.assert_allclose(mutant, RHO * np.log(truth[:, 0]), atol=1e-12)  # мутант считает от факта: известный ответ мутанта иной


def test_mutant_jensen_inside_recursion_is_caught():
    buf, _, tk, jm, X1 = _world()
    mod = hand_model(("A",), b=(RHO, 0, 0), icpt=0.0)
    honest = I.recurse(mod, tk, X1, buf, jm, 22)
    jensen = I.recurse(mod, tk, X1, buf, jm, 22, lambda lnf, k: np.exp(lnf + 0.5 * 0.3 ** 2))
    assert not np.allclose(jensen, honest, atol=1e-6)


def test_step_is_session_of_own_ticker_and_calendar_days_are_caught(monkeypatch):
    p = synth(1500)
    pr = data.pairs(p, S.H)
    idx = pr.index.to_numpy()
    assert (I.sessions_between(p, idx, pr["tp"].to_numpy()) == 22).all()
    cal = (pr["date"] + pd.Timedelta(days=22)).to_numpy()  # мутант: «22 шага» по календарным дням
    assert not (I.sessions_between(p, idx, cal) == 22).all()
    with pytest.raises(ValueError, match="сессий"):
        I.check_sessions(p, idx, cal, 22)
    real = data.pairs

    def bad(panel, h, scale="O"):
        out = real(panel, h, scale)
        return out.assign(tp=out["date"] + pd.Timedelta(days=22)) if h == S.H else out

    monkeypatch.setattr(I.data, "pairs", bad)
    with pytest.raises(ValueError):
        I.base_forecast(p, "dev")


def test_step1_equals_final_h1_on_synthetic_panel_bitwise(monkeypatch):
    p = synth(2200)
    monkeypatch.setitem(engine._PANELS, "dev", p)
    monkeypatch.setattr(engine, "_BASE", {})
    ref = engine.base_forecast(I.CFG, 1, "dev")
    got = I.base_forecast(p, "dev", steps=1)
    m = got.merge(ref[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left", suffixes=("", "_ref"), validate="one_to_one")
    assert len(m) > 1000 and not m["lnf_ref"].isna().any()
    assert (m["lnf"].to_numpy() == m["lnf_ref"].to_numpy()).all()


def test_step1_equals_saved_final_h1_real_series_bitwise():
    from models_v2.gl3v.t1s import s_calc
    got = I.base_forecast(s_calc.panel("full"), "full", steps=1)
    sv = pd.read_parquet(S.FINAL_H1, columns=["date", "ticker", "lnf"])
    m = got.merge(sv, on=["date", "ticker"], how="left", suffixes=("", "_sv"), validate="one_to_one")
    assert len(m) > 39000 and not m["lnf_sv"].isna().any()
    assert (m["lnf"].to_numpy() == m["lnf_sv"].to_numpy()).all()
