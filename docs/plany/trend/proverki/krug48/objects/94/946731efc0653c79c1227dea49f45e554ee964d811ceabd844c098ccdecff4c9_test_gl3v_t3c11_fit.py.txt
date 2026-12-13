"""T3C11: шаг обучения на синтетике против независимого эталона; равные веса, QLIKE (знак градиента, центрирование), монотонность, год Y−1 (h1); вложение без опций."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3c11 import fit as F, spec as S
from tests.gl3v_t3c11_helpers import COLS, caught, mutant, oracle, patch_params, spec1, spec22, world

Y, SEED = 2019, 3


def cfg(h, refit=False, ew=False, ql=False, mono=False):
    return S.Cfg(h, refit, ew, ql, mono, S.SEEDS)


@pytest.fixture()
def w22(monkeypatch):
    patch_params(monkeypatch)
    return world(22, seed=5)


@pytest.fixture()
def w1(monkeypatch):
    patch_params(monkeypatch, n=300)
    return world(1, seed=6)


def step(mod, w, h, **kw):
    pr, X, y = w
    return mod.fit_step(pr, X, y, Y, spec22() if h == 22 else spec1(), SEED, S.Cfg(h, kw.get("refit", False), kw.get("ew", False), kw.get("ql", False), kw.get("mono", False), S.SEEDS), COLS)


def check22(mod, w, **kw):
    pr, X, y = w
    r = step(mod, w, 22, **kw)
    o = oracle(pr, X, y, Y, spec22(), SEED, 22, **kw)
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]), "прогноз теста ≠ эталону"
    assert r["meta"]["n_trees"] == o["trees"] and r["meta"]["n_fit"] == o["n_fit"]
    return r


def test_ew_weights_known_answer_and_mean_one():
    pr = pd.DataFrame({"ticker": ["A", "A", "A", "B", "C", "C"]})
    w = F.ew_weights(pr, np.arange(6))
    assert np.allclose(w, [6 / 9, 6 / 9, 6 / 9, 6 / 3, 6 / 6, 6 / 6]) and np.isclose(w.mean(), 1.0)
    assert np.isclose(F.ew_weights(pr, np.array([0, 1, 3]))[2], 3 / (2 * 1)), "веса — по счётчикам переданных строк"


def test_ew_weights_use_only_given_rows_and_mutation_full_counts_caught():
    """«Веса по full»: счётчики бумаг по всем строкам матрицы (включая будущие) вместо строк обучения."""
    pr = pd.DataFrame({"ticker": ["A"] * 5 + ["B"] * 2})

    def check(mod):
        a = mod.ew_weights(pr, np.array([0, 1, 5, 6]))
        b = mod.ew_weights(pr.iloc[[0, 1, 5, 6]].reset_index(drop=True), np.arange(4))
        assert np.array_equal(a, b) and np.allclose(a, 1.0)

    m = mutant("fit", ('tk = pr["ticker"].to_numpy()[np.asarray(idx)]\n    cnt = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy(float)',
                       'tk = pr["ticker"].to_numpy()[np.asarray(idx)]\n    cnt = pd.Series(tk).map(pr["ticker"].value_counts()).to_numpy(float)'), tag="wfull")
    assert not caught(check, F) and caught(check, m)


def test_qlike_gradient_equals_finite_difference_and_sign_mutation_caught():
    y, f = np.array([-3.0, -2.0, 0.5]), np.array([-2.5, -2.2, 0.0])
    L = lambda ff: np.exp(y - ff) - (y - ff) - 1.0
    e = 1e-6

    def check(mod):
        g, h = mod.qlike_obj()(y, f)
        assert np.allclose(g, (L(f + e) - L(f - e)) / (2 * e), atol=1e-6), "градиент ≠ конечным разностям"
        assert np.allclose(h, (L(f + e) - 2 * L(f) + L(f - e)) / e**2, atol=1e-3)
        gw, hw = mod.qlike_obj()(y, f, np.array([2.0, 1.0, 0.5]))
        assert np.allclose(gw, g * [2.0, 1.0, 0.5]) and np.allclose(hw, h * [2.0, 1.0, 0.5])

    m = mutant("fit", ("g, h = 1.0 - r, r", "g, h = r - 1.0, r"), tag="sign")
    assert not caught(check, F) and caught(check, m)


def test_qlike_metric_known_answer():
    assert F.qlike_metric(np.array([0.0, 0.0]), np.array([0.0, 0.0]))[1] == 0.0
    assert np.isclose(F.qlike_metric(np.array([0.0]), np.array([1.0]))[1], np.exp(-1.0) + 1.0 - 1.0)
    assert np.isclose(F.qlike_metric(np.array([0.0, 0.0]), np.array([0.0, 1.0]), np.array([3.0, 1.0]))[1], 0.25 * (np.exp(-1.0) + 1.0 - 1.0))


@pytest.mark.parametrize("kw", [{}, {"ew": True}, {"ql": True}, {"mono": True}, {"ew": True, "ql": True, "mono": True}])
def test_h22_step_equals_independent_oracle(w22, kw):
    check22(F, w22, **kw)


def test_h22_options_change_forecast(w22):
    base = step(F, w22, 22)["test"]["f"].to_numpy()
    for kw in ({"ew": True}, {"ql": True}, {"mono": True}):
        assert not np.array_equal(base, step(F, w22, 22, **kw)["test"]["f"].to_numpy()), f"{kw}: опция не меняет прогноз (проверка слепая)"


def test_monotone_constraint_makes_forecast_nondecreasing_in_rv(monkeypatch):
    patch_params(monkeypatch)
    pr, X, y = world(22, seed=1, slope=-1.5)  # истинная связь убывающая: без ограничения прогноз убывает по rv
    spec = spec22()
    grid = np.zeros((50, 3))
    grid[:, 0] = np.linspace(-2, 2, 50)
    free, _ = F.train(pr, X, y, np.flatnonzero((pr["tp"] <= "2018-12-31").to_numpy()), core.make_params(22, "gbdt", 3) | {"n_estimators": 100, "num_leaves": 7, "min_child_samples": 20}, cfg(22), COLS)
    mono, _ = F.train(pr, X, y, np.flatnonzero((pr["tp"] <= "2018-12-31").to_numpy()), core.make_params(22, "gbdt", 3) | {"n_estimators": 100, "num_leaves": 7, "min_child_samples": 20}, cfg(22, mono=True), COLS)
    assert np.all(np.diff(mono.predict(grid)) >= -1e-12) and np.any(np.diff(free.predict(grid)) < -1e-3), "ограничение +1 обязано сделать прогноз неубывающим по rv"


def test_ql_centers_target_by_weighted_mean_and_adds_it_back(w22):
    pr, X, y = w22
    r = step(F, w22, 22, ql=True, ew=True)
    fit = np.flatnonzero((pr["tp"] <= f"{Y - 2}-12-31").to_numpy())
    assert np.isclose(r["meta"]["b"], np.average(y[fit], weights=F.ew_weights(pr, fit)))


@pytest.mark.parametrize("kw", [{}, {"ew": True}, {"ql": True}, {"ew": True, "ql": True}])
def test_h1_step_with_es_equals_oracle_and_es_block_excluded(w1, kw):
    pr, X, y = w1
    r = step(F, w1, 1, **kw)
    o = oracle(pr, X, y, Y, spec1(), SEED, 1, **kw)
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]) and np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"])
    assert r["meta"]["best_iteration"] == o["bi"] and r["meta"]["n_fit"] == o["n_fit"] and r["meta"]["max_tp_fit"] <= f"{Y - 2}-12-31"


def test_h1_refit_year_y_minus_1_equals_oracle_with_best_iteration_trees(w1):
    pr, X, y = w1
    r = step(F, w1, 1, refit=True, ew=True, ql=True)
    o = oracle(pr, X, y, Y, spec1(), SEED, 1, ew=True, ql=True, refit=True)
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]) and r["meta"]["n_trees"] == max(1, o["bi"]) and r["meta"]["n_ref"] == o["n_ref"] > o["n_fit"]
    assert r["meta"]["max_tp_ref"] <= f"{Y - 1}-12-31"
    assert not np.array_equal(r["test"]["f"].to_numpy(), step(F, w1, 1, ew=True, ql=True)["test"]["f"].to_numpy()), "дообучение обязано менять прогноз"


def test_refit_refused_at_h22(w22):
    with pytest.raises(AssertionError):
        step(F, w22, 22, refit=True)
