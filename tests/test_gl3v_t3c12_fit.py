"""T3C12: наборы признаков (23 собственных, группы 99/80/32), совпадение шага с независимым эталоном, вложение «все столбцы», мутации «не 23 признака» и «перепутанные группы».
Реальные матрицы только читаются (`c2core.matrix2`); боевой реестр тесты не пишут."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3c12 import fit as F, spec as S
from tests.gl3v_t3c12_helpers import COLS, caught, mutant, oracle, patch_own, patch_params, spec1, spec22, world

Y, SEED = 2019, 3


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


def check(mod, w, h, feats, **kw):
    pr, X, y = w
    cfg = S.Cfg(h, feats, S.SEEDS)
    spec = spec22() if h == 22 else spec1()
    r = mod.fit_step(pr, X, y, Y, spec, SEED, cfg, COLS, **kw)
    o = oracle(pr, X, y, Y, spec, SEED, h, S.columns(COLS, feats))
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]), "прогноз теста ≠ эталону"
    assert r["meta"]["n_features"] == len(S.columns(COLS, feats))
    if h == 1:
        assert np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"]), "ES-прогноз ≠ эталону"


def test_honest_paths_are_not_caught(w22, w1):
    for feats in ("all", "own"):
        check(F, w22, 22, feats)
        check(F, w1, 1, feats)


def test_own_subset_differs_from_all_columns(w22):
    pr, X, y = w22
    a = F.fit_step(pr, X, y, Y, spec22(), SEED, S.Cfg(22, "all", S.SEEDS), COLS)["test"]["f"].to_numpy()
    b = F.fit_step(pr, X, y, Y, spec22(), SEED, S.Cfg(22, "own", S.SEEDS), COLS)["test"]["f"].to_numpy()
    assert not np.array_equal(a, b), "набор признаков действует на прогноз"


def test_columns_real_own_is_exactly_23_named_features_and_groups_are_99_80_32():
    cols = data.feature_names("diss")
    idx = S.columns(cols, "own")
    assert len(idx) == 23 and {cols[i] for i in idx} == set(data.OWN_FEATURES)
    g = S.feature_groups(cols)
    assert (len(g["ID"]), len(g["GL"]), len(g["MA"])) == (99, 80, 32)
    allg = g["ID"] + g["GL"] + g["MA"]
    assert len(set(allg)) == 211 and not set(allg) & set(data.OWN_FEATURES)
    for f, n in (("own+ID", 122), ("own+GL", 103), ("own+MA", 55), ("all", 234)):
        assert len(S.columns(cols, f)) == n
    assert {"rv_IMOEX", "close_IMOEX", "idx_RVI_rv_annualized_ma5"} <= set(g["ID"]) and {"vix", "yahoo_vix_ret5"} <= set(g["GL"]) and {"cpi_ru", "key_rate_cbr_diff22"} <= set(g["MA"])


def test_mutation_not_23_features_caught():
    cols = data.feature_names("diss")

    def chk(mod):
        assert len(mod.columns(cols, "own")) == 23

    m = mutant("spec", ("    names = set(data.OWN_FEATURES)\n    if feats", "    names = set(data.OWN_FEATURES) - {\"rv\"}\n    if feats"), tag="own22")
    assert not caught(chk, S) and caught(chk, m)


def test_mutation_group_sizes_assert_in_module_catches_swap():
    """Обмен групп ID и GL меняет размеры 99 / 80 — встроенное утверждение состава обязано падать."""
    cols = data.feature_names("diss")
    m = mutant("spec",('g = {"ID": [c for c in ext if c.startswith(("idx_", "rv_", "close_"))], "GL": [c for c in ext if c.startswith("yahoo_") or c in glob]}',
                        'g = {"ID": [c for c in ext if c.startswith("yahoo_") or c in glob], "GL": [c for c in ext if c.startswith(("idx_", "rv_", "close_"))]}'), tag="swap2")
    with pytest.raises(AssertionError):
        m.feature_groups(cols)


def test_select_refuses_misaligned_columns():
    import pandas as pd
    pr = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    X = pr[["a", "b"]].to_numpy()
    F.select(pr, X, ["a", "b"], [0, 1])
    with pytest.raises(AssertionError):
        F.select(pr, np.roll(X, -1, axis=0), ["a", "b"], [0, 1])
    assert F.select(pr, np.roll(X, -1, axis=0), ["a", "b"], [0, 1], aligned=False).shape == (3, 2)
