"""Р5-GRU: известный ответ разложения QLIKE (уровень + наклон + остаток) на синтетике, М17-свёртка, PIT-режим."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gru22 import decomp as D


def test_two_points_constant_forecast_hand_answer():
    """F ≡ 1, y = [1, e²]: r = y; форма целиком — остаток (наклона нет, F константа)."""
    y, f = [1.0, math.e ** 2], [1.0, 1.0]
    r = D.decompose(y, f)
    mr = (1 + math.e ** 2) / 2
    assert r["q"] == pytest.approx((0 + math.e ** 2 - 2 - 1) / 2, abs=1e-12)
    assert r["level"] == pytest.approx(mr - 1 - math.log(mr), abs=1e-12)
    assert r["resid"] == pytest.approx(math.log(mr) - 1.0, abs=1e-12)
    assert r["slope"] == pytest.approx(0.0, abs=1e-12)


def test_two_points_pure_slope_hand_answer():
    """y = F²: ln y = 2 ln F — линейная связь точная, остаток 0; вся форма — наклон."""
    f = [1.0, math.e]
    y = [1.0, math.e ** 2]
    r = D.decompose(y, f)
    mr = (1 + math.e) / 2
    assert r["b"] == pytest.approx(2.0, abs=1e-12)
    assert r["resid"] == pytest.approx(0.0, abs=1e-12)
    assert r["slope"] == pytest.approx(math.log(mr) - 0.5, abs=1e-12)
    assert r["level"] == pytest.approx(mr - 1 - math.log(mr), abs=1e-12)


def test_constant_ratio_is_pure_level():
    rng = np.random.default_rng(1)
    f = np.exp(rng.normal(size=200))
    r = D.decompose(2.0 * f, f)
    assert r["q"] == pytest.approx(2.0 - math.log(2.0) - 1.0, abs=1e-12)
    assert r["level"] == pytest.approx(r["q"], abs=1e-12)
    assert abs(r["slope"]) < 1e-12 and abs(r["resid"]) < 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_identity_level_slope_resid_equals_qlike(seed):
    rng = np.random.default_rng(seed)
    f = np.exp(rng.normal(size=300))
    y = np.exp(0.7 * np.log(f) + rng.normal(scale=0.8, size=300) + 0.3)
    r = D.decompose(y, f)
    assert r["level"] + r["slope"] + r["resid"] == pytest.approx(r["q"], abs=1e-12)
    assert r["level"] >= 0.0 and r["resid"] >= 0.0


def test_mutant_level_formula_breaks_identity():
    """Подложенная ошибка: уровень = exp(mean e) − 1 − mean e (не QLIKE агрегата отношения) — тождество нарушено."""
    rng = np.random.default_rng(7)
    f = np.exp(rng.normal(size=300))
    y = np.exp(np.log(f) + rng.normal(scale=0.9, size=300) + 0.5)
    r = D.decompose(y, f)
    e = np.log(y / f)
    bad_level = math.exp(e.mean()) - 1 - e.mean()
    assert abs(bad_level + r["slope"] + r["resid"] - r["q"]) > 1e-3


def test_nonpositive_and_short_groups_are_nan():
    assert math.isnan(D.decompose([1.0], [1.0])["q"])
    assert math.isnan(D.decompose([1.0, 0.0], [1.0, 1.0])["q"])


def _tick_frame(n_tick: int) -> pd.DataFrame:
    rows = [{"ticker": f"T{i:02d}", "q": 1.0 + i, "level": 0.1, "slope": 0.1, "resid": 0.1, "bias": 0.0, "corr": 0.5, "b": 1.0, "n": 10.0} for i in range(n_tick)]
    return pd.DataFrame(rows).assign(year=2020)


def test_m17_mean_equal_weights_and_refusal():
    dg = _tick_frame(17)
    out = D.m17_mean(dg, ["year"])
    assert out["q"].iloc[0] == pytest.approx(np.mean([1.0 + i for i in range(17)]))
    assert out["n"].iloc[0] == 170.0
    with pytest.raises(ValueError):
        D.m17_mean(_tick_frame(16), ["year"])


def test_pit_regime_uses_only_past_dates():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=600))
    t = pd.Series(["A"] * 600)
    a = D.pit_regime(x, t)
    x2 = x.copy()
    x2.iloc[400:] += 10.0  # меняем только будущее относительно строки 400
    b = D.pit_regime(x2, t)
    assert (a[:400] == b[:400]).all()
    assert (a[:D.MIN_HIST] == -1).all() and (a[D.MIN_HIST:] >= 0).all()
