"""T3C10H22 (Y1): шаг обучения h22 на синтетике против независимого эталона; мутации: год Y в обучении, эмбарго 1 вместо 22 (№ 228),
блок Y−1 определяет остановку (форма № 99), финальная без последних пар (№ 100), n ≠ n_json."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t3c10h22 import fit as F
from tests.gl3v_t3c10h22_helpers import NTREES, caught, mutant, oracle, patch_params, spec_p, world

Y, SEED = 2019, 3


@pytest.fixture()
def w(monkeypatch):
    patch_params(monkeypatch)
    return world(seed=5)


def _check(mod, w, refit=True):
    pr, X, y = w
    spec = spec_p()
    r = mod.fit_step(pr, X, y, Y, spec, SEED, refit)
    o = oracle(pr, X, y, Y, spec, SEED)
    want = o["y1"] if refit else o["noes"]
    assert np.array_equal(r["test"]["f"].to_numpy(), want), "прогноз теста ≠ эталону"
    assert r["meta"]["n_trees"] == (o["y1_trees"] if refit else o["noes_trees"]) and r["meta"]["n_fit"] == (o["n_ref"] if refit else o["n_fit"])
    return r, o


def test_honest_step_equals_independent_oracle_both_modes(w):
    r, o = _check(F, w, True)
    r0, _ = _check(F, w, False)
    assert not np.array_equal(r["test"]["f"].to_numpy(), r0["test"]["f"].to_numpy()), "дообучение обязано менять прогноз (иначе проверка слепая)"
    assert r["meta"]["max_tp_fit"] <= "2018-12-31" and r0["meta"]["max_tp_fit"] <= "2017-12-31" and o["n_ref"] > o["n_fit"]
    assert r["meta"]["n_max"] == NTREES and 1 <= r["meta"]["n_trees"] <= NTREES


def test_embargo_is_22_sessions_by_target_end_date(w):
    """Закрытые пары — t⁺ ≤ 31.12.(Y−1); последняя дата t обучения Y1 не позже, чем за 22 сессии до границы (на синтетике t⁺ = t + 22 строки)."""
    pr, X, y = w
    r = F.fit_step(pr, X, y, Y, spec_p(), SEED, True)
    cut = np.datetime64("2018-12-31")
    last_t = pr.loc[pr["tp"] <= "2018-12-31", "date"].max()
    assert r["meta"]["max_tp_fit"] <= "2018-12-31" and last_t <= np.busday_offset(cut, -22, roll="backward") + np.timedelta64(0, "D")


def test_mutation_year_Y_in_final_caught(w):
    m = mutant("fit", (".fit(X[idx], y[idx])", ".fit(X[np.union1d(idx, test)], y[np.union1d(idx, test)])"), tag="yearY")
    assert caught(_check, m, w)


def test_mutation_embargo_one_instead_of_22_caught_n228(w):
    """Закрытые пары по дате t + 1 сессия вместо t⁺ (22 сессии): в обучение попадают пары, цель которых накрывает год Y."""
    m = mutant("fit", ("    idx = ref if refit else fit\n", "    idx = np.flatnonzero((pr['date'] + pd.offsets.BDay(1) <= cut).to_numpy()) if refit else fit\n"), tag="emb1")
    assert caught(_check, m, w)


def test_mutation_stopping_block_defines_trees_caught_n99(w):
    """Блок Y−1 исключён из обучения и определяет остановку (n по ES) — не Y1: n не берётся по блоку, блок обязан быть в обучении."""
    m = mutant("fit", (".fit(X[idx], y[idx])", ".fit(X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(20, verbose=False)])"), tag="es_defines_n")
    assert caught(_check, m, w)


def test_mutation_stopping_on_block_inside_training_caught_n99(w):
    """ES-блок Y−1 входит в обучение и в остановку (patience 1): число деревьев и прогноз обязаны совпасть с честным (остановки нет)."""
    m = mutant("fit", (".fit(X[idx], y[idx])", ".fit(X[idx], y[idx], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(1, verbose=False)])"), tag="es_in_train")
    assert caught(_check, m, w)


def test_mutation_final_without_last_pairs_caught_n100(w):
    m = mutant("fit", (".fit(X[idx], y[idx])", ".fit(X[idx[:-252]], y[idx[:-252]])"), tag="last252")
    assert caught(_check, m, w)


def test_mutation_trees_not_n_json_caught(w):
    m = mutant("fit", ("Y, n)).fit(X[idx]", "Y, n // 2)).fit(X[idx]"), tag="ntrees")
    assert caught(_check, m, w)


def test_asserts_refuse_pair_with_target_after_cut(w, monkeypatch):
    """Страховка: если разбиение вернёт пару с t⁺ после 31.12.(Y−1), шаг отказывает до обучения."""
    pr, X, y = w
    real = F.eng.make_split

    def bad(pr_, Y_, spec_):
        fit, es, test, ref = real(pr_, Y_, spec_)
        return fit, es, test, np.concatenate([ref, test[:5]])

    monkeypatch.setattr(F.eng, "make_split", bad)
    with pytest.raises(AssertionError):
        F.fit_step(pr, X, y, Y, spec_p(), SEED, True)


def test_forecast_covers_all_steps_and_perm_changes_forecast(w, monkeypatch):
    pr, X, y = w
    cols = ["x0", "x1", "x2"]
    mat = (pr, X, y, None, None, cols)
    monkeypatch.setattr(F.S, "spec_of", lambda: spec_p())
    cfg = F.S.Cfg(True, NTREES, F.S.SEEDS)
    fc, meta, c = F.forecast(cfg, SEED, "dev", years=(2018, 2019), mat=mat)
    fp, _, _ = F.forecast(cfg, SEED, "dev", years=(2018, 2019), mat=mat, perm=7)
    assert [m["year"] for m in meta] == [2018, 2019] and c == cols and len(fc) > 0 and not np.array_equal(fc["f"].to_numpy(), fp["f"].to_numpy())
