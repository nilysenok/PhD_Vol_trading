"""Р5-C5H22: M_t, HAR рынка, Z2, Z2t — PIT, Д4 (без ffill), вложение, известный ответ, сдвиг без переноса (карточка C5_CARD_h22, ступень S2)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c5 import h22_core as C, h22_mkt as K, h22_syn as W


@functools.lru_cache(maxsize=None)
def _w():
    fr, lf = W.world(n_days=1100, dyn=0.0, nz=0.3, mamp=1.5, mrho=0.99, seed=5)
    return fr, lf, W.monthly_steps(fr)


def _pipe(fr, lf, st):
    z1 = C.z1_walk(fr, st, lf)[0]
    mh = K.mhat_walk(fr, st)[0]
    return z1, mh, K.z2_walk(fr, st, lf, mh, z1)[0], K.z2t_walk(fr, st, lf, mh, z1)[0]


@functools.lru_cache(maxsize=None)
def _res():
    fr, lf, st = _w()
    return (fr, lf, st) + _pipe(fr, lf, st)


def _ql(fr, out, lo) -> float:
    m = (fr["date"] >= lo).to_numpy()
    return float(np.mean(F.qlike_ln(fr["y"].to_numpy(float)[m], out[m])))


def _day(fr, i):
    return np.unique(fr["date"].to_numpy("datetime64[ns]"))[i]


def test_mkt_series_known_answer_no_fill():
    d = pd.Timestamp("2020-03-02")
    rows = [(d, f"T{i:02d}", float(np.exp(i))) for i in range(15)]                    # день 1: все 15
    rows += [(d + pd.Timedelta(days=1), f"T{i:02d}", float(np.exp(i))) for i in range(13)]  # день 2: 13 из 15
    rows += [(d + pd.Timedelta(days=2), f"T{i:02d}", float(np.exp(i))) for i in range(11)]  # день 3: 11 < 12
    fr = pd.DataFrame(rows, columns=["tp", "ticker", "y"])
    M = K.mkt_series(fr)
    assert list(M.index) == [d, d + pd.Timedelta(days=1)]
    assert np.allclose(M.to_numpy(), [np.mean(range(15)), np.mean(range(13))])


def test_har_features_known_answer_and_no_future():
    idx = pd.bdate_range("2020-01-01", periods=40)
    M = pd.Series(np.arange(40, dtype=float), index=idx)
    fr = pd.DataFrame({"date": [idx[30], idx[10], idx[21]]})
    X = K.har_features(fr, M)
    assert np.allclose(X[0], [30.0, 28.0, np.mean(range(9, 31))])
    assert np.isfinite(X[1, :2]).all() and np.isnan(X[1, 2])
    assert np.isfinite(X[2]).all() and np.isclose(X[2, 2], np.mean(range(0, 22)))
    M2 = M.copy()
    M2[idx[31:]] += 100.0
    assert np.array_equal(K.har_features(fr, M2), X, equal_nan=True)


def test_fit_har_exact_linear():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    t = 0.3 + X @ np.array([0.5, 0.2, 0.1])
    assert np.allclose(K.fit_har(X, t), [0.3, 0.5, 0.2, 0.1])


def test_mhat_ignores_rows_with_future_tp():
    fr, lf, st = _w()
    T0 = pd.Timestamp(_day(fr, 700))
    bad = fr.copy()
    bad.loc[(fr["tp"] > T0).to_numpy(), "y"] *= 7.0
    m = (fr["date"] <= T0).to_numpy()
    a, b = K.mhat_walk(fr, st)[0], K.mhat_walk(bad, st)[0]
    assert np.isfinite(a[m]).sum() > 1000 and np.array_equal(a[m], b[m], equal_nan=True)


def test_mhat_informative_in_market_world():
    fr, lf, st, z1, mh, z2, z2t = _res()
    ok = np.isfinite(mh)
    d = fr.assign(mh=mh, ly=np.log(fr["y"])).loc[ok].groupby("date")[["mh", "ly"]].mean()
    assert d.corr().iloc[0, 1] > 0.5


def test_z2_pit_future_rows_do_not_change_past():
    fr, lf, st, z1, mh, z2, z2t = _res()
    T0 = pd.Timestamp(_day(fr, 700))
    bad = fr.copy()
    bad.loc[(fr["tp"] > T0).to_numpy(), "y"] *= 7.0
    m = (fr["date"] <= T0).to_numpy()
    out = _pipe(bad, lf, st)
    for a, b in zip((z1, mh, z2, z2t), out):
        assert np.array_equal(a[m], b[m], equal_nan=True)


def test_nesting_beta_one_bitwise_and_fallback(monkeypatch):
    fr, lf, st, z1, mh, z2, z2t = _res()
    nan = ~np.isfinite(mh)
    first = (fr["date"] < pd.Timestamp(_day(fr, 100))).to_numpy()
    assert nan[first].all() and np.array_equal(z2[nan], z1[nan])
    monkeypatch.setattr(C, "GRID", np.array([1.0]))
    assert np.array_equal(K.z2_walk(fr, st, lf, mh, lf)[0], lf)
    assert np.array_equal(K.z2t_walk(fr, st, lf, mh, lf)[0], lf)


def test_z2_beats_z1_and_shifted_control_in_market_world():
    fr, lf, st, z1, mh, z2, z2t = _res()
    lo = pd.Timestamp(_day(fr, 800))
    assert _ql(fr, z2, lo) < _ql(fr, z1, lo) - 0.03
    assert _ql(fr, z2t, lo) > _ql(fr, z2, lo) + 0.03


def test_shift_known_answer_no_wrap_one_value_per_date():
    fr, lf, st, z1, mh, z2, z2t = _res()
    sh = K.shift_mhat(fr, mh)
    d = fr["date"].to_numpy("datetime64[ns]")
    u = np.unique(d)
    v = pd.Series(mh).groupby(d).first().reindex(u).to_numpy()
    s = pd.Series(sh).groupby(d)
    assert (s.nunique() <= 1).all()
    got = s.first().reindex(u).to_numpy()
    assert np.isnan(got[:K.SHIFT]).all()
    assert np.array_equal(got[K.SHIFT:], v[:-K.SHIFT], equal_nan=True)
    first = (fr["date"] < pd.Timestamp(u[K.SHIFT])).to_numpy()
    assert np.array_equal(z2t[first], z1[first])
