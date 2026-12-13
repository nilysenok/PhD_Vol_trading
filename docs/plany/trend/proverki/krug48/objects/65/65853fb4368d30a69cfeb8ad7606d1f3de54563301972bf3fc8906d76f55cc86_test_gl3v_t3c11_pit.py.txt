"""T3C11: PIT и мутации шага обучения — «год Y в обучении» (финальная модель), «эмбарго 1 вместо h» (№ 228), «ES-блок в обучении» (№ 99), «веса по full», «знак градиента QLIKE».
Каждый мутант — копия модуля `t3c11.fit` с одной подменой; проверка — сравнение шага с независимым эталоном (`tests/gl3v_t3c11_helpers.oracle`)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t3c11 import fit as F, spec as S
from tests.gl3v_t3c11_helpers import COLS, caught, mutant, oracle, patch_params, spec1, spec22, world

Y, SEED = 2019, 3
FIRST = "train(pr, X, y, fit, eng._params(spec, h, seed, Y, n), cfg, cols, es if use_es else None)"
FINAL = "train(pr, X, y, ref, eng._params(spec, h, seed, Y, max(1, bi)), cfg, cols, None)"


@pytest.fixture()
def w22(monkeypatch):
    patch_params(monkeypatch)
    return world(22, seed=5)


@pytest.fixture()
def w1(monkeypatch):
    patch_params(monkeypatch, n=300)
    return world(1, seed=6)


def check(mod, w, h, **kw):
    pr, X, y = w
    cfg = S.Cfg(h, kw.get("refit", False), kw.get("ew", False), kw.get("ql", False), kw.get("mono", False), S.SEEDS)
    r = mod.fit_step(pr, X, y, Y, spec22() if h == 22 else spec1(), SEED, cfg, COLS)
    o = oracle(pr, X, y, Y, spec22() if h == 22 else spec1(), SEED, h, **kw)
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]), "прогноз теста ≠ эталону"
    if h == 1:
        assert np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"]), "ES-прогноз ≠ эталону"


def test_honest_paths_are_not_caught(w22, w1):
    check(F, w22, 22)
    check(F, w22, 22, ew=True, ql=True, mono=True)
    check(F, w1, 1, refit=True, ew=True)


def test_mutation_year_Y_in_final_model_caught(w1):
    m = mutant("fit", (FINAL, FINAL.replace("train(pr, X, y, ref,", "train(pr, X, y, np.union1d(ref, test),")), tag="yearY")
    assert caught(check, m, w1, 1, refit=True)


def test_mutation_embargo_one_instead_of_h_caught_n228(w22):
    """Закрытые пары первой модели — по дате t + 1 сессия вместо t⁺ (22 сессии): в обучение попадают пары, цель которых накрывает следующий год."""
    m = mutant("fit", (FIRST, FIRST.replace("train(pr, X, y, fit,", "train(pr, X, y, np.flatnonzero((pr['date'] + pd.offsets.BDay(1) <= cut2).to_numpy()),")), tag="emb1")
    assert caught(check, m, w22, 22)


def test_mutation_es_block_in_training_caught_n99(w1):
    m = mutant("fit", (FIRST, FIRST.replace("train(pr, X, y, fit,", "train(pr, X, y, np.union1d(fit, es),")), tag="esblock")
    assert caught(check, m, w1, 1)


def test_mutation_weights_by_full_counts_caught(w22):
    m = mutant("fit", ('cnt = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy(float)', 'cnt = pd.Series(tk).map(pr["ticker"].value_counts()).to_numpy(float)'), tag="wfull")
    assert caught(check, m, w22, 22, ew=True)


def test_mutation_qlike_gradient_sign_caught(w22):
    m = mutant("fit", ("g, h = 1.0 - r, r", "g, h = r - 1.0, r"), tag="sign")
    assert caught(check, m, w22, 22, ql=True)


def test_mutation_weights_dropped_caught(w22):
    m = mutant("fit", ("w = ew_weights(pr, idx) if cfg.ew else None", "w = None"), tag="wdrop")
    assert caught(check, m, w22, 22, ew=True)


def test_mutation_ql_without_centering_caught(w22):
    m = mutant("fit", ("b = float(np.average(y[idx], weights=w)) if cfg.ql else 0.0", "b = 0.0"), tag="nocenter")
    assert caught(check, m, w22, 22, ql=True)


def test_mutation_monotone_dropped_caught(w22):
    m = mutant("fit", ('p["monotone_constraints"] = f7.mono_vector(cols)', 'p["monotone_constraints"] = [0] * len(cols)'), tag="nomono")
    assert caught(check, m, w22, 22, mono=True)


def test_synthetic_mono_vector_has_one_column(w22):
    from models_v2.gl3v.t3c7 import fit as f7
    assert sum(f7.mono_vector(COLS)) == 1 and f7.mono_vector(COLS)[0] == 1
