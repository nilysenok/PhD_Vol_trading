"""Симметричный GARCH(1,1) (`m7z/gjr3_sym.py`, Р3-GJR): известный ответ на симулированном GARCH, отказы проверки сходимости, PIT шага, мутации.

Тест в сеть не ходит, боевых файлов не читает.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.m7 import gjr
from models_v2.gl3v.m7z import gjr3_sym as S
from models_v2.gl3v.m7z import gjr_close_fit as F

OM, AL, BE = 0.05, 0.08, 0.90


def _sim(n: int, seed: int = 3):
    rng = np.random.default_rng(seed)
    r, s2 = np.empty(n), np.empty(n)
    s2[0] = OM / (1 - AL - BE)
    for t in range(n):
        if t:
            s2[t] = OM + AL * r[t - 1] ** 2 + BE * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_normal()
    return r, s2


def _bars(years=(2016, 2017, 2018, 2019), nb=8, seed=5) -> pd.DataFrame:
    days = [d for y in years for d in pd.bdate_range(f"{y}-01-02", f"{y}-12-30")]
    r, _ = _sim(len(days) * nb, seed)
    b = pd.DataFrame({"date": np.repeat(days, nb), "r": r})
    b["slot"] = np.tile(["G"] + [f"{10 + i}:00" for i in range(nb - 1)], len(days))
    return b


def test_fit_recovers_known_parameters_with_gamma_zero():
    r, _ = _sim(20000)
    p, k, why = S.fit_checked(r)
    assert p["gamma[1]"] == 0.0 and abs(p["alpha[1]"] - AL) < 0.02 and abs(p["beta[1]"] - BE) < 0.03
    assert abs(gjr.persistence(p) - (AL + BE)) < 0.03


def test_filter_equals_manual_symmetric_recursion_and_next_step_ignores_sign():
    r, _ = _sim(3000)
    p = pd.Series({"omega": OM, "alpha[1]": AL, "gamma[1]": 0.0, "beta[1]": BE})
    s2 = S.filtered_s2(r, p)
    man = np.empty_like(s2)
    man[0] = s2[0]
    for t in range(1, len(r)):
        man[t] = OM + AL * r[t - 1] ** 2 + BE * man[t - 1]
    assert np.allclose(s2[500:], man[500:], rtol=1e-9)
    for sign in (-1.0, 1.0):  # σ²_{N+1} не зависит от знака r_N
        assert gjr.sigma2_next(p, [sign * 2.0], [1.5])[0] == pytest.approx(OM + AL * 4.0 + BE * 1.5)


def test_mutation_gamma_nonzero_changes_next_step_and_is_caught():
    bad = pd.Series({"omega": OM, "alpha[1]": AL, "gamma[1]": 0.05, "beta[1]": BE})
    assert gjr.sigma2_next(bad, [-2.0], [1.5])[0] != pytest.approx(OM + AL * 4.0 + BE * 1.5)
    r, _ = _sim(3000)
    good = S.with_gamma0(pd.Series({"omega": OM, "alpha[1]": AL, "beta[1]": BE}))
    assert good["gamma[1]"] == 0.0 and list(good.index) == list(gjr.NAMES)
    assert not np.allclose(S.filtered_s2(r, good), np.asarray(S._model(r).fix(good[list(S.NAMES3)]).conditional_volatility) ** 2 * 1.01)


def test_judge_refusals():
    ok = pd.Series({"omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.9})
    st = np.array([0.1, 0.05, 0.8])
    assert S.judge(ok, st, 1.0, 0) == ""
    assert S.judge(ok, st, 1.0, 1) == "не сошлась"
    assert S.judge(ok, ok.values.copy(), 1.0, 0) == "решение = старту"
    assert S.judge(ok.copy().set_axis(ok.index).where(ok.index != "beta[1]", 0.9995).where(ok.index != "alpha[1]", 0.01), st, 1.0, 0) == "π на границе"
    assert S.judge(ok.where(ok.index != "alpha[1]", 5e-5), st, 1.0, 0) == "параметр на границе"
    assert S.judge(ok.where(ok.index != "omega", 1e-9), st, 1.0, 0) == "параметр на границе"
    bad = ok.copy()
    bad["beta[1]"] = np.nan
    assert S.judge(bad, st, 1.0, 0) == "не сошлась"


def test_mutation_pi_limit_removed_is_caught(monkeypatch):
    p = pd.Series({"omega": 0.05, "alpha[1]": 0.0105, "beta[1]": 0.989})  # π = 0.9995 ∈ [0.999; 1)
    st = np.array([0.1, 0.05, 0.8])
    assert S.judge(p, st, 1.0, 0) == "π на границе"
    monkeypatch.setattr(F, "PI_MAX", 1.0)
    assert S.judge(p, st, 1.0, 0) == ""  # мутант пропускает — тест выше на честном пределе его ловит


def test_declared_starts_are_symmetric_and_consistent_with_close_starts():
    st = S.declared_starts(2.0)
    assert len(st) == len(F.STARTS) and all(len(s) == 3 for s in st)
    for (pi, a, _g), s in zip(F.STARTS, st):
        assert s[0] == pytest.approx((1 - pi) * 2.0) and s[1] == a and s[1] + s[2] == pytest.approx(pi)


def test_step_rows_pit_future_bars_do_not_change_forecast_and_refusal_paths(monkeypatch):
    b = _bars()
    out, fl, last = S.step_rows(b, "X", 2018)
    assert fl["status"] == "ok" and last["gamma[1]"] == 0.0 and (out[["f1", "f5", "f22"]] > 0).all().all()
    b2 = b.copy()
    last_day = b2["date"].max()
    b2.loc[b2["date"] == last_day, "r"] *= 50.0  # меняем только последний день года 2019
    o1, _, _ = S.step_rows(b, "X", 2019)
    o2, _, _ = S.step_rows(b2, "X", 2019)
    m = o1["date"] < last_day
    assert np.array_equal(o1.loc[m, ["f1", "f5", "f22"]].to_numpy(), o2.loc[o2["date"] < last_day, ["f1", "f5", "f22"]].to_numpy())
    assert not np.array_equal(o1.loc[~m, "f1"].to_numpy(), o2.loc[o2["date"] == last_day, "f1"].to_numpy())

    def refuse(r):
        raise F.FitRefusal("0: π на границе")
    monkeypatch.setattr(S, "fit_checked", refuse)
    none, fl2, lp = S.step_rows(b, "X", 2018, None)
    assert none is None and fl2["status"] == "none" and lp is None
    fb, fl3, lp3 = S.step_rows(b, "X", 2018, last)
    assert fl3["status"] == "fallback" and fb is not None and lp3 is last
    assert fl3["omega"] == last["omega"]


def test_symmetric_differs_from_gjr_on_asymmetric_data():
    rng = np.random.default_rng(9)
    n, r, s2 = 20000, np.empty(20000), np.empty(20000)
    s2[0] = 1.0
    for t in range(n):
        if t:
            s2[t] = 0.05 + (0.02 + 0.15 * (r[t - 1] < 0)) * r[t - 1] ** 2 + 0.85 * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_normal()
    pg, _, _ = F.fit_checked(r)
    ps, _, _ = S.fit_checked(r)
    assert pg["gamma[1]"] > 0.05 and ps["gamma[1]"] == 0.0
