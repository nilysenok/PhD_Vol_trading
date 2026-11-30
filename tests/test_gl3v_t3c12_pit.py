"""T3C12: PIT и мутации шага обучения — «признак дня d+1», «эмбарго 1 вместо h» (№ 228), «ES-блок в обучении» (№ 99).
Каждый мутант — копия модуля `t3c12.fit` с одной подменой; проверка — сравнение шага с независимым эталоном (`tests/gl3v_t3c12_helpers.oracle`)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t3c12 import fit as F, spec as S
from tests.gl3v_t3c12_helpers import COLS, caught, mutant, oracle, patch_own, patch_params, spec1, spec22, world

Y, SEED = 2019, 3
FIT22 = "fit(Xs[fit], y[fit], **kw)"


@pytest.fixture()
def w22(monkeypatch):
    patch_params(monkeypatch)
    patch_own(monkeypatch)
    return world(22, seed=5)


@pytest.fixture()
def w1(monkeypatch):
    patch_params(monkeypatch, n=300)
    patch_own(monkeypatch)
    return world(1, seed=6)


def check(mod, w, h, feats="own", **kw):
    pr, X, y = w
    spec = spec22() if h == 22 else spec1()
    r = mod.fit_step(pr, X, y, Y, spec, SEED, S.Cfg(h, feats, S.SEEDS), COLS, **kw)
    o = oracle(pr, X, y, Y, spec, SEED, h, S.columns(COLS, feats))
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]), "прогноз теста ≠ эталону"
    if h == 1:
        assert np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"]), "ES-прогноз ≠ эталону"


def test_honest_is_not_caught(w22, w1):
    check(F, w22, 22)
    check(F, w1, 1)


def test_mutation_feature_of_day_d_plus_1_caught_by_alignment_and_by_oracle(w22):
    """Признаки строки d взяты со строки d+1 (сдвиг вперёд): встроенная проверка выравнивания падает; без неё прогноз расходится с эталоном."""
    m = mutant("fit", ("    Xs = X[:, idx]\n", "    Xs = np.roll(X[:, idx], -1, axis=0)\n"), tag="dplus1")
    assert caught(check, m, w22, 22), "выравнивание строки с днём пары"
    assert caught(check, m, w22, 22, aligned=False), "без проверки выравнивания — прогноз ≠ эталону"
    assert not caught(check, F, w22, 22, aligned=False)


def test_mutation_embargo_one_instead_of_h_caught_n228(w22):
    """Закрытые пары обучения — по дате t + 1 сессия вместо t⁺ (22 сессии): в обучение попадают пары, цель которых накрывает следующий год."""
    m = mutant("fit", (FIT22, "fit(Xs[np.flatnonzero((pr['date'] + pd.offsets.BDay(1) <= cut2).to_numpy())], y[np.flatnonzero((pr['date'] + pd.offsets.BDay(1) <= cut2).to_numpy())], **kw)"), tag="emb1")
    assert caught(check, m, w22, 22) and not caught(check, F, w22, 22)


def test_mutation_es_block_in_training_caught_n99(w1):
    m = mutant("fit", (FIT22, "fit(Xs[np.union1d(fit, es)], y[np.union1d(fit, es)], **kw)"), tag="esblock")
    assert caught(check, m, w1, 1) and not caught(check, F, w1, 1)


def test_mutation_test_year_pairs_in_training_caught(w22):
    """Пары года Y в обучении: утверждения шага (`ref ∩ test`) и эталон ловят подмену обучения всеми парами до конца года Y."""
    m = mutant("fit", (FIT22, "fit(Xs[np.flatnonzero((pr['date'].dt.year <= Y).to_numpy())], y[np.flatnonzero((pr['date'].dt.year <= Y).to_numpy())], **kw)"), tag="yearY")
    assert caught(check, m, w22, 22)


def test_steps_assertions_refuse_unclosed_fit_block(monkeypatch, w22):
    """Утверждение шага: обучение с t⁺ после 31.12.(Y−2) отвергается (подмена деления)."""
    pr, X, y = w22
    from models_v2.gl3v.t3 import eng
    real = eng.make_split

    def bad(pr_, Y_, spec_):
        fit, es, test, ref = real(pr_, Y_, spec_)
        return np.flatnonzero((pr_["date"].dt.year < Y_).to_numpy()), es, test, ref

    monkeypatch.setattr(eng, "make_split", bad)
    with pytest.raises(AssertionError):
        F.fit_step(pr, X, y, Y, spec22(), SEED, S.Cfg(22, "own", S.SEEDS), COLS)
