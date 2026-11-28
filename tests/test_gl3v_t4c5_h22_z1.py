"""Р5-C5H22: Z1, Z1t, Z1c — PIT, вложение, известный ответ, контроль (карточка C5_CARD_h22, ступень S1)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c5 import h22_core as C, h22_syn as W


@functools.lru_cache(maxsize=None)
def _w(kind: str):
    kw = dict(noise=dict(dyn=0.0, nz=0.5, seed=1), info=dict(dyn=1.0, nz=0.0, seed=2))[kind]
    fr, lf = W.world(**kw)
    return fr, lf, W.monthly_steps(fr)


def _ql(fr, out, lo="2019-08-01") -> float:
    m = (fr["date"] >= lo).to_numpy()
    return float(np.mean(F.qlike_ln(fr["y"].to_numpy(float)[m], out[m])))


def _betas(log, n=10) -> list:
    return [r["beta"] for r in log[-n:]]


def test_expanding_mean_known_answer():
    fr = pd.DataFrame({"date": list(pd.bdate_range("2020-01-01", periods=4)) * 2, "ticker": ["A"] * 4 + ["B"] * 4})
    v = np.array([1.0, 3.0, 5.0, 7.0, 10.0, np.nan, 20.0, 30.0])
    out = C.expanding_mean(fr, v, 2)
    assert np.isnan(out[[0, 4, 5]]).all()
    assert np.allclose(out[[1, 2, 3, 6, 7]], [2.0, 3.0, 4.0, 15.0, 20.0])


def test_anchor_ignores_future_forecasts():
    fr, lf, _ = _w("noise")
    D = pd.Timestamp("2019-06-03")
    lf2 = np.where((fr["date"] > D).to_numpy(), lf + 5.0, lf)
    a, a2 = C.anchor_pit(fr, lf), C.anchor_pit(fr, lf2)
    m = (fr["date"] <= D).to_numpy()
    assert np.array_equal(a[m], a2[m], equal_nan=True) and np.isfinite(a[m]).any()
    assert np.isnan(a[(fr["date"].groupby(fr["ticker"]).cumcount() < C.MIN_ANCH - 1).to_numpy()]).all()


def test_nesting_beta_one_is_input_bitwise(monkeypatch):
    fr, lf, st = _w("noise")
    out, log = C.z1_walk(fr, st, lf)
    early = [r for r in log if r["beta"] == 1.0]
    assert early and np.array_equal(out[st[0].test], lf[st[0].test])
    monkeypatch.setattr(C, "GRID", np.array([1.0]))
    assert np.array_equal(C.z1_walk(fr, st, lf)[0], lf)
    assert np.array_equal(C.z1c_walk(fr, st, lf)[0], lf)
    a, dp, lfc = C.control_inputs(fr, lf)
    assert np.array_equal(C.z1t_walk(fr, st, lf)[0], lfc)


def test_noise_dynamics_shrinks_to_anchor():
    fr, lf, st = _w("noise")
    out, log = C.z1_walk(fr, st, lf)
    assert max(_betas(log)) <= 0.2
    a = C.anchor_pit(fr, lf)
    last = st[-1].test
    assert np.allclose(out[last], a[last] + (np.asarray(_betas(log))[-1]) * (lf[last] - a[last]))
    assert _ql(fr, out) < _ql(fr, lf) - 0.02


def test_informative_dynamics_keeps_beta_and_beats_control():
    fr, lf, st = _w("info")
    z1, l1 = C.z1_walk(fr, st, lf)
    zt, lt = C.z1t_walk(fr, st, lf)
    assert min(_betas(l1)) >= 0.9 and max(_betas(lt)) <= 0.3
    assert _ql(fr, zt) > _ql(fr, z1) + 0.1


def test_noise_world_control_equals_stage_up_to_level():
    """Динамика ≡ шум: Z1t ≈ Z1 по потере (контроль сохранил уровень; урок C4)."""
    fr, lf, st = _w("noise")
    z1, zt = C.z1_walk(fr, st, lf)[0], C.z1t_walk(fr, st, lf)[0]
    assert abs(_ql(fr, zt) - _ql(fr, z1)) < 0.03


def test_control_keeps_anchor_and_only_permutes_deviation():
    fr, lf, _ = _w("info")
    a = C.anchor_pit(fr, lf)
    a2, dp, lfc = C.control_inputs(fr, lf)
    dev = lf - a
    assert np.array_equal(a, a2, equal_nan=True) and np.array_equal(np.isnan(dev), np.isnan(dp))
    assert not np.array_equal(dev, dp, equal_nan=True)
    for ix in C._by_ticker(fr):
        assert np.array_equal(np.sort(dev[ix][np.isfinite(dev[ix])]), np.sort(dp[ix][np.isfinite(dp[ix])]))
    assert np.array_equal(C.perm_dev(fr, dev), dp, equal_nan=True)


def test_z1c_anchor_is_cross_section_mean_and_loses_ticker_level():
    fr, lf, st = _w("noise")
    a = C.anchor_pit(fr, lf)
    ac = C.cross_anchor(fr, a)
    d = fr["date"].to_numpy()
    k = int(np.flatnonzero(np.isfinite(a))[5])
    assert np.isclose(ac[k], np.nanmean(a[d == d[k]])) and np.array_equal(np.isnan(ac), np.isnan(a))
    z1, z1c = C.z1_walk(fr, st, lf)[0], C.z1c_walk(fr, st, lf)[0]
    assert _ql(fr, z1c) > _ql(fr, z1) + 0.05


def test_closed_filter_makes_loose_train_equal_closed_train():
    fr, lf, st = _w("noise")
    loose = W.monthly_steps(fr, closed_only=False)
    for fn in (C.z1_walk, C.z1t_walk, C.z1c_walk):
        assert np.array_equal(fn(fr, st, lf)[0], fn(fr, loose, lf)[0])


def test_unclosed_rows_do_not_change_forecasts():
    """Порча y строк с t⁺ > даты шага (в том числе в обучении «по дате») прогноз не меняет."""
    fr, lf, st = _w("info")
    loose = W.monthly_steps(fr, closed_only=False)
    T0 = pd.Timestamp("2019-09-02")
    bad = fr.copy()
    bad.loc[(fr["tp"] > T0).to_numpy(), "y"] = 1e-3
    m = (fr["date"] <= T0).to_numpy()
    for fn in (C.z1_walk, C.z1t_walk, C.z1c_walk):
        assert np.array_equal(fn(bad, loose, lf)[0][m], fn(fr, loose, lf)[0][m])
