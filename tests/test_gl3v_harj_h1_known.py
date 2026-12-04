"""HARJ-H1: известные ответы форм 1а/1б/1в на синтетике (Т8), фильтр невменяемости (Т4), σ̂² и поправка σ̂²/2 (Т5), метрики. Мутанты — источник-копии модулей с одной подложенной правкой (`kit.load_mutant`)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, evalq, m17
from models_v2.gl3v.harj_h1 import calc, kit, metr, spec as S
from models_v2.gl3v.t1 import engine

CALC = "models_v2.gl3v.harj_h1.calc"


def _linear_pr(form: str, n_per: int = 500, seed: int = 3):
    """Пары двух бумаг 2014–2021 с точной линейной зависимостью цели от регрессоров в шкале формы: известные коэффициенты."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-01", "2021-12-31")[:n_per * 4]
    d = np.tile(days[: len(days) // 2 * 2], 1)
    date = np.concatenate([d, d])
    tk = np.array(["A"] * len(d) + ["B"] * len(d))
    X = rng.uniform(0.5, 2.0, (len(date), 4))
    beta, alpha = np.array([2.0, 1.0, 0.5, 3.0]), 0.7
    yhat = X @ beta + alpha
    y = {"lvl": yhat, "sqrt": yhat ** 2, "ln": np.exp(yhat) - 1e-10}[form]
    pr = pd.DataFrame({"date": date, "ticker": tk, "y": y, "tp": date + pd.Timedelta(days=1)})
    return pr, X, np.ones(len(pr), bool), tk, beta, alpha


@pytest.mark.parametrize("form", ["lvl", "sqrt", "ln"])
def test_known_answer_ols_in_three_forms(form):
    pr, X, ok, tk, beta, alpha = _linear_pr(form)
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    m = calc.fit_anchor(pr, X, ok, tk, cfg, 2019, form, "pool")
    assert np.allclose(m["coef"][:4], beta, atol=1e-6) and abs(m["coef"][4] - alpha) < 1e-6
    assert m["s2"] < 1e-12  # точная линейная модель: остаточная дисперсия ≈ 0


def test_known_answer_fe_intercepts_per_ticker():
    pr, X, ok, tk, beta, alpha = _linear_pr("ln")
    pr.loc[pr["ticker"] == "B", "y"] = np.exp(np.log(pr.loc[pr["ticker"] == "B", "y"] + 1e-10) + 0.4) - 1e-10  # у бумаги B свободный член на 0,4 больше
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "fe"})
    m = calc.fit_anchor(pr, X, ok, tk, cfg, 2019, "ln", "fe")["mod"]["t"]
    assert abs(m["A"][1] - alpha) < 1e-6 and abs(m["B"][1] - (alpha + 0.4)) < 1e-6 and np.allclose(m["A"][0], beta, atol=1e-6)


def test_sigma_equals_independent_residual_variance_ddof_n_minus_p():
    rng = np.random.default_rng(5)
    pr, X, ok, tk, beta, alpha = _linear_pr("ln")
    noise = rng.normal(0, 0.1, len(pr))
    pr["y"] = np.exp(np.log(pr["y"] + 1e-10) + noise)
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    m = calc.fit_anchor(pr, X, ok, tk, cfg, 2019, "ln", "pool")
    tr = calc.train_rows(pr, cfg, 2019)
    Z = np.column_stack([X[tr], np.ones(len(tr))])
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    b = np.linalg.lstsq(Z, yt, rcond=None)[0]
    want = float(((yt - Z @ b) ** 2).sum() / (len(tr) - 5))
    assert abs(m["s2"] - want) < 1e-12 and m["n_train"] == len(tr)


def _panel_forms():
    raw = pd.DataFrame({"date": pd.bdate_range("2016-01-01", periods=60), "ticker": "A"})
    raw["rv"] = np.linspace(1e-4, 4e-4, 60)
    raw["jump"] = np.where(np.arange(60) % 3 == 0, 0.0, 1e-5 * np.arange(60))
    return kit.finish(raw)


def prop_forms(mod):
    """Известный ответ регрессоров: lvl — J в уровнях; sqrt — √J; ln — ln J со сторожем; d, w, m в шкале формы."""
    p = _panel_forms()
    ok_row = 30
    d, w, m = p["rv"], p["rv"].rolling(5).mean(), p["rv"].rolling(22).mean()
    for form, tr in (("lvl", lambda v: v), ("sqrt", np.sqrt), ("ln", lambda v: np.log(np.clip(v, 1e-10, None)))):
        X, ok = mod.x_form(p, form)
        for j, ser in enumerate((d, w, m, p["jump"])):
            assert abs(X[ok_row, j] - tr(ser.iloc[ok_row])) < 1e-12, (form, j)
    assert X[0, 3] == pytest.approx(np.log(1e-10))  # ln: J = 0 → сторож ln(1e-10)
    f = lambda form: mod.to_f(np.array([0.3]), form, 0.2, "sig")[0]  # noqa: E731
    assert f("lvl") == 0.3 and f("sqrt") == pytest.approx(0.09) and f("ln") == pytest.approx(np.exp(0.3 + 0.1))
    assert mod.to_f(np.array([0.3]), "ln", 0.2, "none")[0] == pytest.approx(np.exp(0.3))


def test_forms_known_answer():
    prop_forms(calc)


@pytest.mark.parametrize("tag,old,new", [
    ("ln_J_in_levels", 'if form == "ln":\n        return C3.x_of', 'if form in ("ln", "lvl"):\n        return C3.x_of'),
    ("sqrt_F_exp", "return yhat ** 2", "return np.exp(yhat)"),
    ("sigma_not_halved", "s2 / 2 if kal", "s2 if kal"),
    ("lvl_F_squared", "    if form == \"lvl\":\n        return yhat", "    if form == \"lvl\":\n        return yhat ** 2"),
])
def test_forms_mutants_caught(tag, old, new):
    with pytest.raises((AssertionError, KeyError, ValueError)):
        prop_forms(kit.load_mutant(CALC, old, new, tag))


def test_filter_replaces_by_training_mean_and_counts():
    yhat = np.array([-0.1, 0.0, 0.5, 1.0, 1.2, np.nan])
    out, bad = calc.filter_levels(yhat, 0.0, 1.0, 0.4)
    assert out.tolist() == [0.4, 0.0, 0.5, 1.0, 0.4, 0.4] and bad.tolist() == [True, False, False, False, True, True]
    assert (out > -1e-300).all() and np.isfinite(out).all()


def _forecast_with_extremes(mod):
    """Панель, где в тесте регрессоры большие: прогноз уровней выходит за границы цели обучения якоря."""
    raw = kit.raw_panel(seed=2)
    raw_big = kit.perturb(raw, "2019-01-01", 40.0)
    p = kit.finish(raw_big)
    step = S.BY_N["1a"]
    fr, info = mod.forecast(p, step, "dev")
    return fr, info


def test_filter_bounds_from_training_of_own_anchor():
    fr, info = _forecast_with_extremes(calc)
    assert fr["repl"].sum() > 0 and (fr["f"] > 0).all() and np.isfinite(fr["f"]).all()
    for y, g in fr.groupby("step"):
        a = int(y) - ((int(y) - 2017) % 2)  # якорь k = 2
        r = g[g["repl"]]
        assert np.allclose(r["f"], info[a]["mean"])  # замена — средним цели обучения своего якоря


@pytest.mark.parametrize("tag,old,new", [
    ("filter_off", 'yhat, repl = filter_levels(yhat, m["lo"], m["hi"], m["mean"])', 'repl = np.zeros(len(te), bool)'),
    ("bounds_from_forecast", 'filter_levels(yhat, m["lo"], m["hi"], m["mean"])', "filter_levels(yhat, yhat.min(), yhat.max(), yhat.mean())"),
    ("mean_of_forecast", 'filter_levels(yhat, m["lo"], m["hi"], m["mean"])', 'filter_levels(yhat, m["lo"], m["hi"], float(np.mean(yhat)))'),
])
def test_filter_mutants_caught(tag, old, new):
    mod = kit.load_mutant(CALC, old, new, tag)
    with pytest.raises(AssertionError):
        fr, info = _forecast_with_extremes(mod)
        assert fr["repl"].sum() > 0 and (fr["f"] > 0).all() and np.isfinite(fr["f"]).all()
        for y, g in fr.groupby("step"):
            a = int(y) - ((int(y) - 2017) % 2)
            assert np.allclose(g[g["repl"]]["f"], info[a]["mean"])


def test_negative_forecast_without_filter_is_refused_by_evalq_align():
    """Без фильтра отрицательный прогноз уровней не проходит оценку (`evalq.align`) — фильтр обязателен."""
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "ticker": ["A"], "rv": [1e-4], "f": [-1e-5]})
    with pytest.raises(evalq.KeyMismatch):
        evalq.align({"a": df})


def test_m17_known_answer_two_tickers_mean_of_ticker_means():
    p = {"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"]), "ticker": ["A", "A", "B", "B"], "rv": [1.0, 1.0, 1.0, 1.0], "f": [1.0, 2.0, 1.0, 1.0]}
    L = evalq.align({"a": pd.DataFrame(p)})
    T = m17.per_ticker(L, ["a"], [2020])
    q = lambda r: r - np.log(r) - 1  # noqa: E731
    assert T.loc["A", "a"] == pytest.approx((0 + q(0.5)) / 2) and T.loc["B", "a"] == 0.0
    with pytest.raises(m17.M17Refusal):
        m17.m17(T)  # не 17 бумаг: М17 не считается


def test_metr_clip_keeps_only_window_years_and_dev_targets():
    df = pd.DataFrame({"date": pd.to_datetime(["2016-12-30", "2017-01-03", "2021-12-30", "2022-01-03", "2025-12-30", "2026-01-02"]), "tp": pd.to_datetime(["2017-01-03", "2017-01-04", "2022-01-03", "2022-01-04", "2026-01-02", "2026-01-05"])})
    assert len(metr.clip(df, "full")) == 4  # 2017…2025 по дате
    assert metr.clip(df, "dev")["date"].dt.year.tolist() == [2017]  # цель 2021-12-30 лежит в 2022 → вне dev


def test_path_delta_shares_sum_to_one():
    a, b, c = 0.42, 0.40, 0.37
    t = c - a
    s = metr.path_delta(a, b, t)["share_pct"] + metr.path_delta(b, c, t)["share_pct"]
    assert s == pytest.approx(100.0) and metr.path_delta(a, b, t)["delta_pct"] == pytest.approx(100 * (b - a) / a)


def test_spec_estimates_and_params_known():
    assert [s.estimates for s in S.STEPS] == [(15, 25), (15, 25), (15, 25), (18, 30), (66, 110), (66, 110), (110, 198), (130, 234)]
    assert dataclasses.replace(S.BY_N["3"], k=1).estimates == (110, 198)
    assert data.HORIZONS == (1, 5, 22)
