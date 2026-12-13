"""Р5-C6H22: ZY, ZYpool, CL — известный ответ, вложение, PIT, контроль не равен ступени (карточка C6_CARD_h22, ступень S1)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c6 import h22_lvl as L, h22_syn as W


@functools.lru_cache(maxsize=None)
def _w(kind: str):
    kw = dict(noise=dict(dyn=0.0, nz=1.0, seed=3), info=dict(dyn=1.0, nz=0.0, seed=4))[kind]
    fr, lf = W.world(n_days=1100, **kw)
    return fr, lf, W.monthly_steps(fr)


@functools.lru_cache(maxsize=None)
def _run(kind: str):
    fr, lf, st = _w(kind)
    obs = L.rv_obs(fr)
    own = L.level_own(fr, obs)
    zy, log = L.zy_walk(fr, st, lf, own)
    zp, logp = L.zy_walk(fr, st, lf, L.level_pool(fr, obs, own))
    return fr, lf, own, zy, log, zp, logp, L.cl_walk(fr, lf)


def _ql(fr, out, lo="2020-09-01") -> float:
    m = (fr["date"] >= lo).to_numpy()
    return float(np.mean(F.qlike_ln(fr["y"].to_numpy(float)[m], out[m])))


def test_rv_obs_hist_priority_and_refusals():
    d = pd.bdate_range("2020-01-01", periods=5)
    fr = pd.DataFrame({"date": d, "ticker": "A", "y": [1.0, 2.0, 3.0, 4.0, 5.0], "tp": d + pd.offsets.BDay(2)})
    hist = pd.DataFrame({"ticker": "A", "t": [d[0] - pd.offsets.BDay(1), d[2], d[3]], "y": [9.0, 99.0, 99.0]})
    o = L.rv_obs(fr, hist)
    assert o["y"].tolist() == [9.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # история — только до первого t⁺ кадра
    with pytest.raises(ValueError):
        L.rv_obs(fr.assign(y=[1.0, 2.0, 3.0, 4.0, -1.0]))
    with pytest.raises(ValueError):
        L.rv_obs(pd.concat([fr, fr.assign(y=fr["y"] + 1.0)]))   # одна (бумага, t⁺), разные y
    assert len(L.rv_obs(pd.concat([fr, fr]))) == 5              # полный дубль строки — одно наблюдение


def test_level_own_is_arithmetic_mean_known_answer(monkeypatch):
    monkeypatch.setattr(L, "MIN_Y", 2)
    t = pd.bdate_range("2020-01-01", periods=4)
    fr = pd.DataFrame({"date": t, "ticker": "A", "y": [1.0, 9.0, 1.0, 9.0], "tp": t})
    got = L.level_own(fr, L.rv_obs(fr))
    assert np.isnan(got[0]) and np.allclose(got[1:], [5.0, 11 / 3, 5.0])  # не среднее ln: exp(mean ln y) = 3 при [1, 9]


def test_level_closed_pairs_only_and_future_y_ignored():
    fr, lf, _ = _w("noise")
    D = pd.Timestamp("2021-06-01")
    bad = fr.assign(y=np.where((fr["tp"] > D).to_numpy(), fr["y"] * 50.0, fr["y"]))
    a, b = L.level_own(fr, L.rv_obs(fr)), L.level_own(bad, L.rv_obs(bad))
    m = (fr["date"] <= D).to_numpy()
    assert np.isfinite(a[m]).any() and np.array_equal(a[m], b[m], equal_nan=True)
    assert not np.array_equal(a[~m], b[~m], equal_nan=True)


def test_level_defined_only_after_min_closed_pairs():
    fr, _, _ = _w("noise")
    own = L.level_own(fr, L.rv_obs(fr))
    k = fr.groupby("ticker").cumcount().to_numpy()
    # строка k (дата с номером k): закрытых наблюдений k + 1 − 22 (первое t⁺ — сессия 22)
    assert np.array_equal(np.isfinite(own), k + 1 - 22 >= L.MIN_Y)


def test_pool_level_is_common_and_differs_from_own():
    fr, lf, own, *_ = _run("noise")
    pool = L.level_pool(fr, L.rv_obs(fr), own)
    ok = np.isfinite(own)
    assert np.array_equal(ok, np.isfinite(pool))
    last = (fr["date"] == fr["date"].max()).to_numpy()
    assert np.ptp(pool[last]) == 0.0 and np.ptp(own[last]) > 0.5


def test_nesting_w_zero_is_input_bitwise(monkeypatch):
    fr, lf, st = _w("noise")
    out, log = L.zy_walk(fr, st, lf, L.level_own(fr, L.rv_obs(fr)))
    early = [r for r in log if r["w"] == 0.0]
    assert early and np.array_equal(out[st[0].test], lf[st[0].test])
    assert np.array_equal(out[np.isnan(L.level_own(fr, L.rv_obs(fr)))], lf[np.isnan(L.level_own(fr, L.rv_obs(fr)))])
    monkeypatch.setattr(F, "fit_pi", lambda y, a, b: 0.0)
    assert np.array_equal(L.zy_walk(fr, st, lf, L.level_own(fr, L.rv_obs(fr)))[0], lf)


def test_noise_forecast_pulls_to_level_and_beats_pool_and_cl():
    fr, lf, own, zy, log, zp, logp, cl = _run("noise")
    assert min(r["w"] for r in log[-10:]) >= 0.9
    q0, q = _ql(fr, lf), _ql(fr, zy)
    assert q < q0 - 0.3
    assert _ql(fr, zp) > q + 0.05 and _ql(fr, cl) > q + 0.3       # контроли не повторяют ступень


def test_informative_forecast_keeps_input():
    fr, lf, own, zy, log, *_ = _run("info")
    assert max(r["w"] for r in log[-10:]) <= 0.3
    assert _ql(fr, zy) <= _ql(fr, lf) + 0.01


def test_cl_equals_kl3_known_answer_and_nesting():
    fr, lf, *_, cl = _run("noise")
    k = fr["date"].max()
    i = int(np.flatnonzero((fr["date"] == k).to_numpy())[0])
    cl_ok = (fr["tp"] <= k).to_numpy()
    c = np.mean(fr["y"].to_numpy(float)[cl_ok] / np.exp(lf[cl_ok]))
    assert abs(cl[i] - (lf[i] + np.log(c))) < 1e-9
    assert np.array_equal(cl[:50], lf[:50])                          # < 60 закрытых пар: c = 1


def test_w_uses_only_pairs_closed_at_month_start():
    """Шаги подают обучение по дате < начала месяца (незакрытые пары внутри); защита фильтрует t⁺ ≤ начала: порча y с t⁺ > начала не меняет w месяца."""
    fr, lf, _ = _w("noise")
    st = W.monthly_steps(fr, closed_only=False)
    k = len(st) - 3
    S0 = fr["date"].iloc[st[k].test].min()
    bad = fr.assign(y=np.where((fr["tp"] > S0).to_numpy(), fr["y"] * 50.0, fr["y"]))   # t⁺ = S0 уже известна на S0 (закрыта)
    a = L.zy_walk(fr, st, lf, L.level_own(fr, L.rv_obs(fr)))
    b = L.zy_walk(bad, st, lf, L.level_own(bad, L.rv_obs(bad)))
    assert a[1][k]["w"] > 0.5 and a[1][k]["w"] == b[1][k]["w"]   # выход месяца зависит от y с t⁺ ≥ начала только через Ȳ дней месяца (законно)
