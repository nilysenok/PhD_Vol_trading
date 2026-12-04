"""В2-H1A: метрики и вердикты. Известный ответ; «попробуй сломать»: перепутанный знак, граничные значения, p без +1, ключи TR."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import metrics, render, report

TICK = [f"T{i:02d}" for i in range(17)]


def _series(x0, seed=0, noise=0.0):
    """ln(f/rv) = x0 + шум; QLIKE строки = exp(−x) + x − 1."""
    d = pd.bdate_range("2017-02-01", "2021-12-28")
    df = pd.DataFrame([(x, t) for t in TICK for x in d], columns=["date", "ticker"])
    df["rv"] = np.exp(np.random.default_rng(0).normal(-8, 0.3, len(df)))  # факт общий для всех зёрен
    df["f"] = df["rv"] * np.exp(x0 + noise * np.random.default_rng(seed).normal(size=len(df)))
    return df


def _q(x):
    return np.exp(-x) + x - 1


def test_known_answer_and_sign():
    from models_v2.gl3v.common import evalq
    L = evalq.align({"b": _series(0.4), "c": _series(0.1)})
    assert np.isclose(metrics.m17(L, "b"), _q(0.4)) and np.isclose(metrics.gain(L, "b", "c"), (1 - _q(0.1) / _q(0.4)) * 100)
    assert metrics.gain(L, "c", "b") < 0  # перепутанный порядок — знак минус
    base, cand = {42: _series(0.4, 1, 0.05)}, {42: _series(0.1, 1, 0.05)}
    r = metrics.compare(base, cand)
    assert r["gain"] > 50 and r["years_better"] == 5 and r["tickers_better"] == 17 and r["seed_gain"][42] > 50 and r["p_dm"] < 0.01
    rev = metrics.compare(cand, base)  # кандидат хуже базы
    assert rev["gain"] < 0 and rev["years_better"] == 0 and rev["tickers_better"] == 0 and rev["seed_gain"][42] < 0 and rev["p_dm"] > 0.99


def test_m17_requires_17_tickers():
    from models_v2.gl3v.common import evalq
    df = _series(0.5)
    df = df[df["ticker"] != "T00"]
    with pytest.raises(RuntimeError):
        metrics.m17(evalq.align({"x": df}), "x")


def _base_row(**kw):
    r = {"gain": 1.0, "years_better": 4, "worst_year": -2.0, "tickers_better": 12, "seed_gain": {42: 1, 43: 1, 44: 1}, "p_dm": 0.05}
    r.update(kw)
    return r


def test_conditions_boundaries():
    ok = metrics.conditions(_base_row(), p_ctrl=0.05)
    assert all(ok.values()) and metrics.passed(ok)
    assert metrics.conditions(_base_row(gain=0.4999), p_ctrl=0.05)["a"] is False
    assert metrics.conditions(_base_row(gain=0.5), p_ctrl=0.05)["a"] is True
    assert metrics.conditions(_base_row(worst_year=-5.0))["b"] is True  # граница включена
    assert metrics.conditions(_base_row(worst_year=-5.01))["b"] is False
    assert metrics.conditions(_base_row(years_better=2))["b"] is False
    assert metrics.conditions(_base_row(tickers_better=9))["v"] is False
    assert metrics.conditions(_base_row(seed_gain={42: 1, 43: -0.01, 44: 1}))["g"] is False
    assert metrics.conditions(_base_row(p_dm=0.10))["d"] is False  # строго меньше 0,10
    assert metrics.conditions(_base_row(), p_ctrl=0.10)["e"] is False
    assert metrics.conditions(_base_row())["e"] is None and not metrics.passed(metrics.conditions(_base_row()))


def test_control_p_known_answers():
    assert np.isclose(metrics.control_p(1.0, [0.5] * 20), 1 / 21)
    assert np.isclose(metrics.control_p(1.0, [0.5] * 19 + [1.0]), 2 / 21)  # равный реальному — не лучше
    assert np.isclose(metrics.control_p(1.0, [2.0] * 20), 1.0)
    assert metrics.control_p(1.0, [0.5] * 19 + [1.0]) < 0.10 < metrics.control_p(1.0, [0.5] * 18 + [1.0, 1.0])


def test_verdict_text_names_failed_condition():
    r = {"cfg": "VOL", "gain": 1.2, "cond": {"a": True, "b": True, "v": True, "g": True, "d": False, "e": True}}
    assert "(д) DM" in render.verdict(r) and render.verdict(r).startswith("отклонена")
    r["cond"]["d"] = False
    r2 = {"cfg": "BOTH", "gain": 1.6, "cond": {k: True for k in "abvgde"} | {"zh": True}}
    assert "ворота цепочки 1,5 % открыты" in render.verdict(r2)
    assert "ворота" not in render.verdict({**r2, "gain": 1.4})
    assert render.verdict({"cfg": "RNG", "gain": 1.0, "cond": {"a": True, "b": True, "v": True, "g": True, "d": True, "e": None}}).endswith("итог не вынесен")


def _fake_ext(tmp_path, shift_days=0, x_tr=0.4):
    d = tmp_path / "data/regen/gl3v/T3"
    d.mkdir(parents=True)
    for s in (42, 43, 44):
        b = _series(x_tr, seed=s)
        b.assign(date=b["date"] + pd.Timedelta(days=shift_days)).to_parquet(d / f"T3c10.TR.h1.s{s}.parquet")
        es = b.assign(f_es=b["f"], step=2017)[["date", "ticker", "rv", "f_es", "step"]]
        es.to_parquet(d / f"T3c10.TR.h1.es.s{s}.parquet")
    return tmp_path


def test_ensemble_is_geometric_half_known_answer(tmp_path):
    base = {s: _series(0.0, seed=s, noise=0.05) for s in (42, 43, 44)}
    ext = _fake_ext(tmp_path, x_tr=0.4)
    r = report.ens_row(base, ext)
    assert r["cfg"] == "H1-5" and r["cond"]["e"] is None
    # ln F = ½·ln F2f + ½·ln TR: смещение ≈ 0,2 против 0 у базы → эффект отрицателен; точный ответ — по смещению 0,2
    assert r["gain"] < 0
    assert abs(r["m17"] - _q(0.2)) < 5e-3  # шум базы 0,05 даёт добавку ≈ σ²/2 = 0,00125


def test_ensemble_refuses_tr_shifted_by_one_day(tmp_path):
    base = {s: _series(0.0, seed=s, noise=0.05) for s in (42, 43, 44)}
    with pytest.raises(RuntimeError):
        report.ens_row(base, _fake_ext(tmp_path, shift_days=1))
