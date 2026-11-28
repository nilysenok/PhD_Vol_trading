"""Р5-C6H1, G2/G4: помесячная поправка — известный ответ на синтетике, вложение (нет сигнала ≡ база), оператор S."""
import numpy as np
import pytest

from models_v2.gl3v.t4 import c1_stage as ST
from models_v2.gl3v.t4c6 import h1_walk as W
from models_v2.gl3v.t4c6.h1_syn import make_panel


def qlike(y, lf):
    r = y / np.exp(lf)
    return float(np.mean(r - np.log(r) - 1.0))


@pytest.fixture(scope="module")
def panel():
    fr, feat = make_panel(n_days=700, n_tick=6, seed=11, beta=0.3)
    return fr, feat, ST.steps_of(fr)


def test_known_answer_slope_and_gain(panel):
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    out, log = W.run_step("N1", fr, feat, lf0, steps)
    on = [m for m in log if m["on"]]
    assert len(on) >= 12
    corr_ = out - lf0
    q = W.x_of("N1", fr, feat)
    act = np.isin(np.arange(len(fr)), np.concatenate([s.test for s, m in zip(steps, log) if m["on"]]))
    # истина: ln y − lf = 0,3·q + шум; оценка в нормировке S (среднее множителя 1) ≈ 0,3·q
    slope = np.polyfit(q[act], corr_[act], 1)[0]
    assert slope == pytest.approx(0.3, abs=0.03)
    assert qlike(fr["y"].to_numpy()[act], out[act]) < qlike(fr["y"].to_numpy()[act], lf0[act]) - 0.02
    assert all(m["g1"] > 0 for m in on)


def test_operator_s_mean_multiplier_is_one_on_applied(panel):
    fr, feat, steps = panel
    _, log = W.run_step("N1", fr, feat, fr["lf"].to_numpy(float), steps)
    assert all(m["mean_a"] == pytest.approx(1.0, abs=1e-12) for m in log if m["on"])


def test_warmup_rows_equal_base_bitwise(panel):
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    out, log = W.run_step("N1", fr, feat, lf0, steps)
    off = np.concatenate([s.test for s, m in zip(steps, log) if not m["on"]])
    assert len(off) > 0 and (out[off] == lf0[off]).all()  # пул < 252 сессий — база


def test_nesting_feature_all_nan_is_base_bitwise(panel):
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    out, log = W.corr_walk(fr, steps, np.full(len(fr), np.nan), lf0)
    assert (out == lf0).all() and not any(m["on"] for m in log)


def test_nesting_constant_feature_gives_zero_correction(panel):
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    out, log = W.corr_walk(fr, steps, np.full(len(fr), 3.0), lf0)
    assert np.abs(out - lf0).max() < 1e-9 and any(m["on"] for m in log)  # x̃ ≡ 0 → h = γ₀ → S даёт ln A = 0


def test_no_signal_gives_no_gain():
    fr, feat = make_panel(n_days=700, n_tick=6, seed=12, signal=False)
    steps, lf0 = ST.steps_of(fr), fr["lf"].to_numpy(float)
    out, log = W.run_step("N1", fr, feat, lf0, steps)
    act = np.concatenate([s.test for s, m in zip(steps, log) if m["on"]])
    assert np.abs(out[act] - lf0[act]).mean() < 0.05


def test_g2_runs_over_s1_output(panel):
    fr, feat, steps = panel
    lf1, _ = W.run_step("N1", fr, feat, fr["lf"].to_numpy(float), steps)
    lf2, log = W.run_step("G2", fr, feat, lf1, steps)
    assert np.isfinite(lf2).all() and any(m["on"] for m in log)
    # x_G в синтетике — чистый шум: поправка мала
    assert np.abs(lf2 - lf1).max() < 0.5


def test_unknown_step_refused(panel):
    fr, feat, steps = panel
    with pytest.raises(KeyError):
        W.run_step("N2", fr, feat, fr["lf"].to_numpy(float), steps)
