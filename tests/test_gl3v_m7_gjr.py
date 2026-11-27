"""M7-R, GJR-GARCH: известный ответ, сверка с arch, PIT (будущие бары), затухание по h, мутации."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.m7 import gjr, spec

P = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.08, "beta[1]": 0.88})  # π = 0,97


def test_flat_forecast_when_start_equals_unconditional_level():
    v = P["omega"] / (1 - gjr.persistence(P))
    for h in (1, 5, 22):
        assert gjr.forecast_h(P, v, 10, h) == pytest.approx(10 * v)


def test_forecast_matches_arch_analytic_and_differs_by_h():
    from arch import arch_model
    rng = np.random.default_rng(1)
    r = rng.standard_normal(3000) * 3
    m = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="normal").fix(P)
    s2 = np.asarray(m.conditional_volatility) ** 2
    n, N = 7, 2500
    f = m.forecast(horizon=n * 3, start=N, method="analytic", reindex=False).variance.values[0]
    s2n = gjr.sigma2_next(P, r[N], s2[N])
    assert s2n == pytest.approx(f[0])
    got = [gjr.forecast_h(P, s2n, n, h) for h in (1, 5)]
    assert got[0] == pytest.approx(f[:n].sum())
    f5 = m.forecast(horizon=n * 5, start=N, method="analytic", reindex=False).variance.values[0]
    assert got[1] == pytest.approx(f5[4 * n:5 * n].sum())
    s_hi = 3 * P["omega"] / (1 - gjr.persistence(P))   # старт выше V: прогноз обязан затухать по h
    a = [gjr.forecast_h(P, s_hi, n, h) for h in (1, 5, 22)]
    assert a[0] > a[1] > a[2]                           # мутация «без затухания» даёт равные значения


def test_igarch_boundary_matches_arch_analytic():
    from arch import arch_model
    q = pd.Series({"omega": 0.5, "alpha[1]": 0.25, "gamma[1]": 0.1, "beta[1]": 0.70})   # π = 1
    assert gjr.persistence(q) == pytest.approx(1.0)
    r = np.random.default_rng(2).standard_normal(1500) * 3
    m = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="normal").fix(q)
    N, n = 1200, 6
    f = m.forecast(horizon=n * 4, start=N, method="analytic", reindex=False).variance.values[0]
    s2n = gjr.sigma2_next(q, r[N], np.asarray(m.conditional_volatility)[N] ** 2)
    for h in (1, 3, 4):
        assert gjr.forecast_h(q, s2n, n, h) == pytest.approx(f[(h - 1) * n:h * n].sum())


def test_artefact_bar_zeroed_not_dropped(monkeypatch, tmp_path):
    bars = _fake_bars(days=30)
    bars.loc[100:, "close"] = bars.loc[100:, "close"] * 100.0   # постоянный скачок цены ×100 в одном баре (как IRAO 2015-01-20)
    bars.to_parquet(tmp_path / "ZZ.parquet")
    monkeypatch.setattr(spec, "BARS", tmp_path)
    b = gjr.load_bars("ZZ", "dev")
    assert b["bad"].sum() == 1 and (b.loc[b["bad"], "r"] == 0).all() and len(b) == len(bars) - 1
    assert b["r"].abs().max() < gjr.ARTEFACT


def _fake_bars(seed=0, days=1500, per=10):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2014-06-02", periods=days)
    begin = np.repeat(d.values, per) + np.tile(np.arange(per) * np.timedelta64(10, "m"), days) + np.timedelta64(10, "h")
    close = 100 * np.exp(np.cumsum(rng.standard_normal(len(begin)) * 2e-3))
    return pd.DataFrame({"begin": begin, "close": close})


ORIG_FIT = gjr.fit_params


def _run(monkeypatch, bars, steps, mutant=False):
    def lb(tk, scope):
        b = bars.copy()
        b["date"] = b["begin"].dt.normalize()
        b["r"] = np.log(b["close"] / b["close"].shift(1)) * gjr.SCALE
        b["bad"] = False
        return b.dropna(subset=["r"]).reset_index(drop=True)
    monkeypatch.setattr(gjr, "load_bars", lb)
    if mutant:  # подгонка по всем барам вместо баров <= 31.12.(Y−1)
        full = lb("X", "dev")["r"].values
        monkeypatch.setattr(gjr, "fit_params", lambda r: ORIG_FIT(full))
    return gjr.run_ticker("X", "dev", steps=steps)[0]


def test_future_bars_do_not_change_past_forecasts_and_mutation_is_caught(monkeypatch):
    bars = _fake_bars()
    cut = bars["begin"].iloc[-1000]
    fut = bars.copy()
    m = fut["begin"] > cut
    fut.loc[m, "close"] = fut.loc[m, "close"] * np.exp(np.cumsum(np.random.default_rng(5).standard_normal(int(m.sum())) * 1e-2))
    a, b = _run(monkeypatch, bars, (2017,)), _run(monkeypatch, fut, (2017,))
    old = a["date"] <= cut.normalize()
    assert old.sum() > 50
    for c in ("f1", "f5", "f22", "f_now"):
        np.testing.assert_array_equal(a.loc[old, c].values, b.loc[b["date"] <= cut.normalize(), c].values)
    # мутация: подгонка по всем барам — прошлые прогнозы начинают зависеть от будущего, тест обязан это увидеть
    monkeypatch.setattr(gjr, "fit_params", ORIG_FIT)
    a2, b2 = _run(monkeypatch, bars, (2017,), True), _run(monkeypatch, fut, (2017,), True)
    assert not np.array_equal(a2.loc[old, "f5"].values, b2.loc[b2["date"] <= cut.normalize(), "f5"].values)


def test_nhat_is_median_of_last_five_sessions_including_day_t():
    d = pd.Series(pd.to_datetime(["2020-01-01"] * 4 + ["2020-01-02"] * 6 + ["2020-01-03"] * 5 + ["2020-01-06"] * 9
                                 + ["2020-01-07"] * 7 + ["2020-01-08"] * 3))
    g = gjr.day_ends(d)
    assert g["size"].tolist() == [4, 6, 5, 9, 7, 3]
    assert np.isnan(g["nhat"].iloc[3]) and g["nhat"].iloc[4] == 6.0 and g["nhat"].iloc[5] == 6.0
    assert g["last"].tolist() == [3, 9, 14, 23, 30, 33]


def test_flags_and_fallback_when_fit_fails(monkeypatch):
    bars, calls = _fake_bars(), []
    real = gjr.fit_params

    def flaky(r):
        calls.append(len(r))
        return (real(r) if len(calls) == 1 else (None, False))
    monkeypatch.setattr(gjr, "fit_params", flaky)
    b = bars.copy()
    monkeypatch.setattr(gjr, "load_bars", lambda tk, sc: (b.assign(date=b["begin"].dt.normalize(), bad=False,
                        r=np.log(b["close"] / b["close"].shift(1)) * gjr.SCALE).dropna().reset_index(drop=True)))
    rows, fl = gjr.run_ticker("X", "dev", steps=(2017, 2018))
    assert fl["ok"].tolist() == [1, 0] and set(rows["step"]) == {2017, 2018} and (rows["f1"] > 0).all()


def test_code_sha_excludes_report_and_tracks_model_files():
    assert len(spec.code_sha()) == 64 and spec.EPOCHS == 50 and spec.SEEDS == (42, 43, 44)
