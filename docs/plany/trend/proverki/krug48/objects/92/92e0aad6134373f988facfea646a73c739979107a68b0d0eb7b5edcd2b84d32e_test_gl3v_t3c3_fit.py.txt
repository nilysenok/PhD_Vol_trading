"""Р2-TST, T3c3 (LightGBM h = 22, без ранней остановки): `fit_noes` на синтетическом мире с известным ответом.

Блок Y−1 не участвует в обучении (подмена его целей не меняет прогноз), число деревьев 1 ≤ n ≤ n_json, остановки по валидации нет.
Мутанты (копии `fit.py` в scratchpad): ранняя остановка возвращена, блок Y−1 в обучении (двумя способами), строгое «n == n_json», ослабленная граница.
Реальные ряды и реестр не читаются и не пишутся; 1 поток, 40 деревьев.
"""
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import eng
from tests.gl3v_t3_helpers import patch_params, shuffle_targets, world
from tests.test_gl3v_t3c3_helpers import caught, mutant, real

FIT = real("fit")
Y, N = 2020, 40
FIT_LINE = "m = lgb.LGBMRegressor(**eng._params(spec, H, seed, Y, n)).fit(X[fit], y[fit])"


@pytest.fixture(scope="module")
def w():
    return world(h=22, seed=3, signal=1.0, start="2011-01-03", end="2021-12-31")


@pytest.fixture
def spec(monkeypatch):
    patch_params(monkeypatch, n=N)
    sp = FIT.noes_spec()
    assert sp["ntrees"] == [N] and sp["split"] == "P" and sp["esy"] == 1 and sp["boost"] == "gbdt"
    return sp


def _run(mod, wd, sp, year=Y):
    pr, X, y, _ = wd
    return mod.fit_noes(pr, X, y, year, sp, 42)


def _block_untouched(mod, wd, sp):
    """Подмена целей блока Y−1 (год ES-блока цикла 2) не меняет ни одного прогноза года Y побитно; подмена целей fit — меняет (чувствительность)."""
    pr = wd[0]
    base = _run(mod, wd, sp)["test"]["f"].to_numpy()
    blk = _run(mod, shuffle_targets(wd, (pr["date"].dt.year == Y - 1).to_numpy()), sp)["test"]["f"].to_numpy()
    assert np.array_equal(base, blk), "блок Y−1 влияет на прогноз: он попал в обучение"
    trn = _run(mod, shuffle_targets(wd, (pr["date"].dt.year == Y - 3).to_numpy()), sp)["test"]["f"].to_numpy()
    assert not np.array_equal(base, trn), "тест нечувствителен: подмена целей fit не меняет прогноз"


def test_split_is_p_esy1_and_block_ym1_outside_fit(w, spec):
    pr = w[0]
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    assert len(es) and set(pr.loc[es, "date"].dt.year) == {Y - 1} and not set(fit) & set(es)
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31) and set(pr.loc[test, "date"].dt.year) == {Y}
    meta = _run(FIT, w, spec)["meta"]
    assert meta["n_es_unused"] == len(es) and meta["n_fit"] == len(fit) and meta["max_tp_fit"] <= f"{Y - 2}-12-31"


def test_block_ym1_not_in_training_known_answer(w, spec):
    _block_untouched(FIT, w, spec)


@pytest.mark.parametrize("tag,repl", [
    ("es_block_concat", (FIT_LINE, "m = lgb.LGBMRegressor(**eng._params(spec, H, seed, Y, n)).fit(X[np.concatenate([fit, es])], y[np.concatenate([fit, es])])")),
    ("ref_as_fit", ("fit, es, test, _ = eng.make_split(pr, Y, spec)", "_, es, test, fit = eng.make_split(pr, Y, spec)")),
])
def test_mutation_block_ym1_in_training_caught(w, spec, tag, repl):
    assert caught(_block_untouched, mutant("fit", repl, tag=tag), w, spec)


def test_no_early_stopping_all_n_trees_built(w, spec):
    r = _run(FIT, w, spec)["meta"]
    assert r["n_trees"] == r["n_max"] == N and 1 <= r["n_trees"] <= N


def test_fit_called_without_eval_set_and_callbacks(w, spec, monkeypatch):
    seen = []
    orig = lgb.LGBMRegressor.fit
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda self, *a, **k: (seen.append(k), orig(self, *a, **k))[1])
    _run(FIT, w, spec)
    assert len(seen) == 1 and not seen[0], f"fit получил аргументы остановки: {seen}"


def _no_stop(mod, wd, sp, monkeypatch):
    r = _run(mod, wd, sp)["meta"]
    assert r["n_trees"] == r["n_max"] == N, f"остановка по валидации: n_trees {r['n_trees']} из {r['n_max']}"
    seen = []
    orig = lgb.LGBMRegressor.fit
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda self, *a, **k: (seen.append(k), orig(self, *a, **k))[1])
    _run(mod, wd, sp)
    assert not seen[0], "fit получил eval_set / callbacks"


def test_mutation_early_stopping_returned_caught(w, spec, monkeypatch):
    es = FIT_LINE.replace(".fit(X[fit], y[fit])", ".fit(X[fit], y[fit], eval_set=[(X[es], y[es])], eval_metric=eng.qlike_eval, callbacks=[lgb.early_stopping(1, verbose=False)])")
    assert caught(_no_stop, mutant("fit", (FIT_LINE, es), tag="early_stop_back"), w, spec, monkeypatch)
    assert not caught(_no_stop, FIT, w, spec, monkeypatch)


def _flat_world(w):
    pr, X, _, cols = w
    pr2 = pr.assign(y=1e-4)
    return pr2, X, np.full(len(pr2), np.log(1e-4 + eng.EPS)), cols


def test_saturated_model_with_fewer_trees_is_allowed(w, spec):
    """Цель-константа: LightGBM не находит разбиений и прекращает рост — 1 ≤ n_trees < n_json допустимо (↺ 1 к карточке: не остановка по валидации)."""
    r = _run(FIT, _flat_world(w), spec)["meta"]
    assert 1 <= r["n_trees"] < N and r["n_max"] == N


def test_mutation_strict_equality_caught(w, spec):
    strict = mutant("fit", ("assert 1 <= m.booster_.num_trees() <= n,", "assert m.booster_.num_trees() == n,"), tag="strict_eq")
    assert caught(lambda: _run(strict, _flat_world(w), spec))
    assert not caught(lambda: _run(FIT, _flat_world(w), spec))


def _stub(monkeypatch, n_trees):
    class Stub:
        def __init__(self, **kw):
            self.booster_ = SimpleNamespace(num_trees=lambda: n_trees)

        def fit(self, X, y):
            return self

        def predict(self, X, **kw):
            return np.zeros(len(X))
    monkeypatch.setattr(lgb, "LGBMRegressor", Stub)


def _refuses(mod, wd, sp, monkeypatch, n_trees):
    _stub(monkeypatch, n_trees)
    try:
        _run(mod, wd, sp)
    except AssertionError as e:
        assert "число деревьев вне" in str(e)
        return
    raise AssertionError(f"число деревьев {n_trees} вне [1, {N}] не отвергнуто")


@pytest.mark.parametrize("n_trees", [0, N + 1, 10 * N])
def test_tree_count_outside_1_n_json_refused(w, spec, monkeypatch, n_trees):
    _refuses(FIT, w, spec, monkeypatch, n_trees)


@pytest.mark.parametrize("tag,old,new,n_trees", [
    ("upper_plus_one", "<= n, \"число", "<= n + 1, \"число", N + 1),
    ("lower_zero", "assert 1 <= m.booster_", "assert 0 <= m.booster_", 0),
    ("no_assert", "assert 1 <= m.booster_.num_trees() <= n, \"число деревьев вне [1, n_json]\"", "pass", N + 5),
])
def test_mutation_weakened_tree_bound_caught(w, spec, monkeypatch, tag, old, new, n_trees):
    assert caught(_refuses, mutant("fit", (old, new), tag=tag), w, spec, monkeypatch, n_trees)
