"""Р2-U: числа упрощения — решение по правилу (10), направление DM, общие ключи и среднее по зёрнам, число параметров (известный ответ)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.upr import nums, spec as S


@pytest.mark.parametrize("m_s,p1,goal,exp", [
    (0.480, 0.50, 0.480, True),    # цель: ≤ — граница проходит
    (0.4801, 0.50, 0.480, False),  # чуть выше цели
    (0.40, 0.05, 0.480, True),     # dev: p1 ≥ 0,05 — граница проходит
    (0.40, 0.0499, 0.480, False),  # точная значимо лучше простой
])
def test_decide_simple_boundaries(m_s, p1, goal, exp):
    assert nums.decide(0.42, m_s, p1, goal)["simple"] is exp


@pytest.mark.parametrize("m_s,exp", [(0.42 * 1.02, "простая"), (0.42 * 1.0201, "точная"), (0.30, "простая")])
def test_decide_recommended_two_percent(m_s, exp):
    assert nums.decide(0.42, m_s, 0.5, 9.0)["recommended"] == exp


def test_decide_not_simple_gives_precise_even_if_within_two_percent():
    d = nums.decide(0.42, 0.421, 0.5, 0.40)  # цель не достигнута
    assert not d["simple"] and d["recommended"] == "точная"


def _frames(n=60, seeds=(1.0,), k=1.0):
    d = pd.bdate_range("2018-01-02", periods=n)
    rows = [pd.DataFrame({"date": d, "ticker": t, "rv": 1.0, "f": k * s}) for t in "AB" for s in [1.0]]
    base = pd.concat(rows, ignore_index=True)
    return [base.assign(f=base["f"] * s) for s in seeds]


def test_pair_L_mean_over_seeds_and_common_keys():
    fa, fb = _frames(seeds=(1.0, 2.0)), _frames(n=50, seeds=(1.0,))
    L = nums.pair_L(fa, fb)
    assert len(L) == 100  # пересечение ключей: 50 дней × 2 бумаги
    ql = lambda f: 1 / f - np.log(1 / f) - 1  # noqa: E731
    assert np.allclose(L["a"], (ql(1.0) + ql(2.0)) / 2)
    assert np.allclose(L["b"], ql(1.0))


def test_dm_direction_precise_better_gives_small_p1_and_reverse_large():
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2018-01-02", periods=400)
    rv = np.exp(rng.normal(size=(400, 2)))
    mk = lambda f: pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["A", "B"], 400), "rv": rv.ravel(), "f": f.ravel()})  # noqa: E731
    good, bad = rv * np.exp(rng.normal(0, 0.05, rv.shape)), rv * np.exp(rng.normal(0, 0.8, rv.shape))
    L = nums.pair_L([mk(good)], [mk(bad)])
    assert nums.dm_precise_better(L, 1)["p1"] < 0.001  # a = точная лучше b = простой
    L2 = nums.pair_L([mk(bad)], [mk(good)])
    assert nums.dm_precise_better(L2, 1)["p1"] > 0.999  # перепутанный знак дал бы наоборот


def test_dev_equal_catches_shift_and_missing_rows():
    base = _frames()[0]
    assert nums.dev_equal([base], [base]) == {"n_dev": 120, "n_missing": 0, "max_rel": 0.0}
    shifted = base.assign(f=base["f"] * (1 + 1e-9))
    assert nums.dev_equal([shifted], [base])["max_rel"] == pytest.approx(1e-9, rel=1e-3)
    assert nums.dev_equal([base.iloc[:-5]], [base])["n_missing"] == 5
    with pytest.raises(ValueError):
        nums.dev_equal([base], [base.iloc[:0]])


def test_n_params_known_answer_har():
    c = S.CELLS[0]
    assert (nums.n_params(c, "precise"), nums.n_params(c, "simple"), nums.n_params(c, "lower")) == (25, 20, 9)


def test_n_params_trees_are_inputs():
    assert [(nums.n_params(c, "simple"), nums.n_params(c, "precise")) for c in S.CELLS[1:]] == [(8, 234)] * 2
