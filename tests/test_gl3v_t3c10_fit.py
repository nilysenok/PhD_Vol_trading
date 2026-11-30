"""T3C10 (TR): шаг обучения на синтетике против независимого эталона; мутации № 99 (ES-блок в обучении), № 100 (финальная без последних пар), «год Y в обучении», n ≠ best_iteration."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t3c10 import fit as F
from tests.gl3v_t3c10_helpers import caught, mutant, oracle, patch_params, spec_p, world

Y, SEED = 2019, 3


@pytest.fixture()
def w(monkeypatch):
    patch_params(monkeypatch, n=120)
    return world(h=1, seed=5)


def _check(mod, w, refit=True):
    pr, X, y = w
    spec = spec_p()
    r = mod.fit_step(pr, X, y, Y, spec, SEED, refit)
    o = oracle(pr, X, y, Y, spec, SEED)
    assert r["meta"]["best_iteration"] == o["bi"], "число деревьев ES-фазы расходится с эталоном"
    assert np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"]), "прогноз ES-блока первой моделью ≠ эталону (блок ES или будущее в обучении первой модели)"
    want = o["f_final"] if refit else o["f_first"]
    assert np.array_equal(r["test"]["f"].to_numpy(), want), "прогноз теста ≠ эталону"
    if refit:
        assert r["meta"]["n_ref"] == o["n_ref"] and r["meta"]["n_trees"] == max(1, o["bi"])
    return r, o


def test_honest_step_equals_independent_oracle_both_modes(w):
    r, o = _check(F, w, True)
    r0, _ = _check(F, w, False)
    assert o["bi"] >= 1 and not np.array_equal(r["test"]["f"].to_numpy(), r0["test"]["f"].to_numpy()), "дообучение обязано менять прогноз (иначе проверка слепая)"
    assert r["meta"]["max_tp_ref"] <= "2018-12-31" and r["meta"]["max_tp_fit"] <= "2017-12-31"


def test_es_forecast_is_first_model_in_both_modes(w):
    r, _ = _check(F, w, True)
    r0, _ = _check(F, w, False)
    assert np.array_equal(r["es"]["f_es"].to_numpy(), r0["es"]["f_es"].to_numpy()), "вход K1p не зависит от дообучения"


def test_mutation_es_block_in_first_model_caught(w):
    m = mutant("fit", (".fit(X[fit], y[fit], eval_set=", ".fit(X[np.union1d(fit, es)], y[np.union1d(fit, es)], eval_set="), tag="es99")
    assert caught(_check, m, w)


def test_mutation_final_without_last_pairs_caught(w):
    m = mutant("fit", (".fit(X[ref], y[ref])", ".fit(X[ref[:-252]], y[ref[:-252]])"), tag="last252")
    assert caught(_check, m, w)


def test_mutation_year_Y_in_final_caught(w):
    m = mutant("fit", (".fit(X[ref], y[ref])", ".fit(X[np.union1d(ref, test)], y[np.union1d(ref, test)])"), tag="yearY")
    assert caught(_check, m, w)


def test_mutation_trees_not_best_iteration_caught(w):
    m = mutant("fit", ("Y, max(1, bi))).fit(X[ref]", "Y, max(1, bi) + 7)).fit(X[ref]"), tag="ntrees")
    assert caught(_check, m, w)


def test_asserts_refuse_pair_with_target_after_cut(w, monkeypatch):
    """Страховка: если разбиение вернёт пару с t⁺ после 31.12.(Y−1), шаг отказывает до обучения финальной модели."""
    pr, X, y = w
    real = F.eng.make_split

    def bad(pr_, Y_, spec_):
        fit, es, test, ref = real(pr_, Y_, spec_)
        return fit, es, test, np.concatenate([ref, test[:5]])

    monkeypatch.setattr(F.eng, "make_split", bad)
    with pytest.raises(AssertionError):
        F.fit_step(pr, X, y, Y, spec_p(), SEED, True)
