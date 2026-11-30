"""T3C10 (TR): PIT. Цели пар с t⁺ > 31.12.(Y−1) не влияют ни на ES-фазу, ни на финальную модель, ни на прогноз года Y; мутант «год Y в обучении» меняет прогноз."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c10 import fit as F
from tests.gl3v_t3c10_helpers import caught, mutant, patch_params, spec_p, world

Y, SEED = 2019, 4


@pytest.fixture()
def w(monkeypatch):
    patch_params(monkeypatch, n=120)
    return world(h=1, seed=8)


def _shuffled_after_cut(w, k: int):
    """Копия мира, где цели всех пар с t⁺ > 31.12.(Y−1) переставлены между собой (X, даты и t⁺ не тронуты)."""
    pr, X, y = w
    late = np.flatnonzero((pr["tp"] > pd.Timestamp(Y - 1, 12, 31)).to_numpy())
    perm = np.random.default_rng(k).permutation(late)
    pr2, y2 = pr.copy(), y.copy()
    y2[late] = y[perm]
    pr2.loc[late, "y"] = pr["y"].to_numpy()[perm]
    return pr2, X, y2


def _same_forecast(mod, w, refit=True):
    base = mod.fit_step(w[0], w[1], w[2], Y, spec_p(), SEED, refit)
    for k in (1, 2):
        s = _shuffled_after_cut(w, k)
        r = mod.fit_step(s[0], s[1], s[2], Y, spec_p(), SEED, refit)
        assert np.array_equal(r["test"]["f"].to_numpy(), base["test"]["f"].to_numpy()), "прогноз года Y зависит от целей пар с t⁺ > 31.12.(Y−1)"
        assert np.array_equal(r["es"]["f_es"].to_numpy(), base["es"]["f_es"].to_numpy()), "ES-прогноз зависит от целей будущего"
    return base


def test_future_targets_do_not_change_forecast_or_es(w):
    _same_forecast(F, w, True)
    _same_forecast(F, w, False)


def test_shuffle_is_not_vacuous(w):
    pr, _, _ = w
    n_late = int((pr["tp"] > pd.Timestamp(Y - 1, 12, 31)).sum())
    assert n_late > 1000 and int((pr["date"].dt.year == Y).sum()) > 500


def test_mutation_year_Y_in_final_changes_forecast_and_is_caught(w):
    m = mutant("fit", (".fit(X[ref], y[ref])", ".fit(X[np.union1d(ref, test)], y[np.union1d(ref, test)])"), tag="yearY_pit")
    assert caught(_same_forecast, m, w, True)


def test_mutation_future_pairs_in_first_model_caught(w):
    m = mutant("fit", (".fit(X[fit], y[fit], eval_set=", ".fit(X[np.union1d(fit, test)], y[np.union1d(fit, test)], eval_set="), tag="yearY_first")
    assert caught(_same_forecast, m, w, False)
