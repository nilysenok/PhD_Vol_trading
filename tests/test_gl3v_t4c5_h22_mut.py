"""Р5-C5H22: мутанты № 16–22 карточки C5_CARD_h22 (разд. 5). Каждый: детектор проходит на честном коде и падает (AssertionError) на подложенной ошибке."""
from __future__ import annotations

import functools
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h22_core as C, h22_mkt as K, h22_syn as W


@functools.lru_cache(maxsize=None)
def _noise():
    fr, lf = W.world(dyn=0.0, nz=0.5, seed=1)
    return fr, lf, W.monthly_steps(fr), W.monthly_steps(fr, closed_only=False)


@functools.lru_cache(maxsize=None)
def _info():
    fr, lf = W.world(dyn=1.0, nz=0.0, seed=2)
    return fr, lf, W.monthly_steps(fr)


@functools.lru_cache(maxsize=None)
def _mkt():
    fr, lf = W.world(n_days=1100, dyn=0.0, nz=0.3, mamp=1.5, mrho=0.99, seed=5)
    st = W.monthly_steps(fr)
    return fr, lf, st, K.mhat_walk(fr, st)[0]


def _caught(det, name, mutant, monkeypatch, mod):
    det()                                           # честный код проходит
    monkeypatch.setattr(mod, name, mutant)
    with pytest.raises(AssertionError):
        det()


def _det16():
    fr, lf, _, _ = _noise()
    D = pd.Timestamp("2019-06-03")
    m = (fr["date"] <= D).to_numpy()
    a = C.anchor_pit(fr, lf)
    a2 = C.anchor_pit(fr, np.where((fr["date"] > D).to_numpy(), lf + 5.0, lf))
    assert np.array_equal(a[m], a2[m], equal_nan=True) and np.isfinite(a[m]).any()


def _whole_sample(fr, lf):
    return pd.Series(lf).groupby(fr["ticker"].to_numpy()).transform("mean").to_numpy()


def _with_future(fr, lf):
    """Среднее по прогнозам дат ≤ d + 5 сессий."""
    out = np.full(len(fr), np.nan)
    for ix in C._by_ticker(fr):
        cs, n = np.cumsum(lf[ix]), np.arange(1, len(ix) + 1)
        j = np.minimum(np.arange(len(ix)) + 5, len(ix) - 1)
        out[ix] = np.where(n >= C.MIN_ANCH, cs[j] / n[j], np.nan)
    return out


@pytest.mark.parametrize("mut", [_whole_sample, _with_future])
def test_m16_anchor_whole_sample_or_future_forecasts_caught(monkeypatch, mut):
    _caught(_det16, "anchor_pit", mut, monkeypatch, C)


def _det17():
    fr, lf, _, loose = _noise()
    got, orig = [], C.fit_beta

    def spy(y, a, dev):
        got.append(len(y))
        return orig(y, a, dev)
    with mock.patch.object(C, "fit_beta", spy):
        C.z1_walk(fr, loose, lf)
    a = C.anchor_pit(fr, lf)
    tp, d = fr["tp"].to_numpy("datetime64[ns]"), fr["date"].to_numpy("datetime64[ns]")
    want = []
    for s in loose:
        tr = s.train[tp[s.train] <= d[s.test].min()]
        tr = tr[np.isfinite(a[tr])]
        if len(np.unique(d[tr])) >= C.MIN_POOL:
            want.append(len(tr))
    assert got == want and got


def test_m17_beta_by_pairs_not_closed_to_step_caught(monkeypatch):
    _caught(_det17, "closed", lambda fr, tr, te: tr, monkeypatch, C)


def _det18():
    fr, lf, st = _info()
    betas = [r["beta"] for r in C.z1_walk(fr, st, lf)[1][-10:]]
    assert min(betas) >= 0.9


def test_m18_beta_chosen_by_control_series_caught(monkeypatch):
    orig = C.fit_beta
    _caught(_det18, "fit_beta", lambda y, a, dev: orig(y, a, np.random.default_rng(0).permutation(dev)), monkeypatch, C)


def _det19():
    fr, lf, _ = _info()
    a2, dp, lfc = C.control_inputs(fr, lf)
    a = C.anchor_pit(fr, lf)
    assert np.array_equal(a, a2, equal_nan=True)
    d = lf - a
    assert not np.array_equal(d, dp, equal_nan=True)
    for ix in C._by_ticker(fr):
        assert np.array_equal(np.sort(d[ix][np.isfinite(d[ix])]), np.sort(dp[ix][np.isfinite(dp[ix])]))


def _perm_level_too(fr, lf):
    lfp = C.perm_dev(fr, lf)
    a = C.anchor_pit(fr, lfp)
    return a, lfp - a, lfp


def test_m19_control_permutes_level_together_with_deviation_caught(monkeypatch):
    _caught(_det19, "control_inputs", _perm_level_too, monkeypatch, C)


def _det20():
    fr, lf, st, _ = _mkt()
    T0 = pd.Timestamp(np.unique(fr["date"].to_numpy("datetime64[ns]"))[700])
    bad = fr.copy()
    bad.loc[(fr["tp"] > T0).to_numpy(), "y"] *= 7.0
    m = (fr["date"] <= T0).to_numpy()
    a, b = K.mhat_walk(fr, st)[0], K.mhat_walk(bad, st)[0]
    assert np.isfinite(a[m]).sum() > 1000 and np.array_equal(a[m], b[m], equal_nan=True)


def test_m20_market_forecast_by_pair_with_future_tp_caught(monkeypatch):
    orig = K.har_features
    _caught(_det20, "har_features", lambda fr, M: orig(fr.assign(date=fr["tp"]), M), monkeypatch, K)


def test_m20_market_har_coefficients_on_whole_sample_caught(monkeypatch):
    orig = K.train_pairs
    _caught(_det20, "train_pairs", lambda fr, tr, X: orig(fr, np.arange(len(fr)), X), monkeypatch, K)


def _det21():
    d = pd.Timestamp("2020-03-02")
    rows = [(d, f"T{i:02d}", float(np.exp(i))) for i in range(15)]
    rows += [(d + pd.Timedelta(days=1), f"T{i:02d}", float(np.exp(i))) for i in range(13)]
    rows += [(d + pd.Timedelta(days=2), f"T{i:02d}", float(np.exp(i))) for i in range(11)]
    M = K.mkt_series(pd.DataFrame(rows, columns=["tp", "ticker", "y"]))
    assert len(M) == 2 and np.allclose(M.to_numpy(), [np.mean(range(15)), np.mean(range(13))])


def _ffill_mkt(fr, min_t=12):
    p = fr.assign(ly=np.log(fr["y"])).pivot(index="tp", columns="ticker", values="ly").sort_index().ffill()
    return p.mean(axis=1)


def test_m21_market_includes_ticker_without_row_by_ffill_caught(monkeypatch):
    _caught(_det21, "mkt_series", _ffill_mkt, monkeypatch, K)


def _det22():
    fr, lf, st, mh = _mkt()
    sh = K.shift_mhat(fr, mh)
    d = fr["date"].to_numpy("datetime64[ns]")
    u = np.unique(d)
    v = pd.Series(mh).groupby(d).first().reindex(u).to_numpy()
    s = pd.Series(sh).groupby(d)
    assert (s.nunique() <= 1).all()
    got = s.first().reindex(u).to_numpy()
    assert np.isnan(got[:K.SHIFT]).all() and np.array_equal(got[K.SHIFT:], v[:-K.SHIFT], equal_nan=True)


@pytest.mark.parametrize("mut", [lambda fr, mh, k=K.SHIFT: np.roll(mh, k),
                                 lambda fr, mh, k=K.SHIFT: np.roll(mh, k * fr["ticker"].nunique())])
def test_m22_shift_by_np_roll_or_with_wraparound_caught(monkeypatch, mut):
    _caught(_det22, "shift_mhat", mut, monkeypatch, K)
