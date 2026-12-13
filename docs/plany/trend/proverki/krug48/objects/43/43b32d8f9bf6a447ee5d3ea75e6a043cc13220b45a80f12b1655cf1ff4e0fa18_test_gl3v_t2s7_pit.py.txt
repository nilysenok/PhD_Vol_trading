"""T2S7: потолок ES доходит до модели; PIT обучения при потолках 80 и 120 (№ 228: эмбарго по t⁺, не по году даты), блок ES вне обучения (№ 99); синтетика с t⁺ = дата + 22 суток."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import pytest
from gl3v_t2s6_helpers import cfg, synth

from models_v2.gl3v.common import data
from models_v2.gl3v.t2s6 import calc
from models_v2.gl3v.t2s7 import spec as S

CAPS = (51, 80, 120)


@pytest.fixture
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


@pytest.fixture
def slow_hp(monkeypatch):
    """Крошечная скорость обучения: потеря блока ES падает на каждом дереве, ES не останавливается раньше потолка."""
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.01, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def fc(cx, c, years=(2021,)):
    return calc.series(cx, c, 42, years)[0].sort_values(["date", "ticker"], ignore_index=True)["F"].to_numpy()


def ignores_targets_after(c, after: str) -> bool:
    cx = synth()
    cx2 = synth()
    cx2.y = np.where(cx2.tp > np.datetime64(after), cx2.y * 7.0, cx2.y)
    return bool(np.array_equal(fc(cx, c), fc(cx2, c)))


@pytest.mark.parametrize("cap", CAPS)
def test_cap_reaches_the_model_and_bounds_trees(cap, slow_hp):
    """Потолок передан в XGBoost (`n_estimators`) и ограничивает число деревьев; при медленном обучении ES выбирает именно потолок."""
    cx = synth()
    t, valid = cx.target("abs")
    m, n, inf = calc.fit_anchor(cx, cx.X, t, valid, cfg(cap=cap), 2021, 42)
    assert int(m.get_params()["n_estimators"]) == cap and n == inf["trees"] == cap
    assert m.get_booster().num_boosted_rounds() >= n


def test_mutation_cap_not_passed_is_caught(slow_hp, monkeypatch):
    """Мутант «потолок не доходит до модели»: ES получает потолок 51 вместо объявленного — число деревьев не равно потолку, тест ловит."""
    real = calc.steps.fit_es
    monkeypatch.setattr(calc.steps, "fit_es", lambda X, y, tr, va, hp, seed, cap: real(X, y, tr, va, hp, seed, 51))
    cx = synth()
    t, valid = cx.target("abs")
    assert calc.fit_anchor(cx, cx.X, t, valid, cfg(cap=80), 2021, 42)[1] != 80


def test_higher_cap_gives_more_trees_and_more_leaves_when_es_keeps_improving(slow_hp):
    cx = synth()
    t, valid = cx.target("abs")
    a = calc.fit_anchor(cx, cx.X, t, valid, cfg(cap=51), 2021, 42)[2]
    b = calc.fit_anchor(cx, cx.X, t, valid, cfg(cap=120), 2021, 42)[2]
    assert b["trees"] > a["trees"] and b["leaves"] > a["leaves"] and 0 < b["leaves"] <= 8 * b["trees"]


@pytest.mark.parametrize("cap", (80, 120))
def test_forecasts_ignore_targets_with_tplus_after_cut(cap, small_hp):
    """Якорь 2021: ES-блок — год 2020 (t⁺ ≤ 31.12.2020), обучение — t⁺ ≤ 31.12.2019. Порча целей после границы прогнозов не меняет."""
    assert ignores_targets_after(cfg(cap=cap), "2020-12-31")


@pytest.mark.parametrize("cap", (80, 120))
def test_power_corrupting_targets_before_cut_changes_forecast(cap, small_hp):
    assert not ignores_targets_after(cfg(cap=cap), "2018-12-31")


@pytest.mark.parametrize("cap", (80, 120))
def test_es_block_inside_training_is_refused_mutation_99(cap, small_hp, monkeypatch):
    """Мутант (№ 99): граница обучения совпадает с границей блока ES — блок попадает в обучение; сборка блоков отказывает."""
    monkeypatch.setattr(calc, "cut", lambda year, shift: np.datetime64(f"{int(year) + 1}-12-31"))
    with pytest.raises(AssertionError):
        fc(synth(), cfg(cap=cap))


@pytest.mark.parametrize("cap", (80, 120))
def test_training_by_year_of_date_instead_of_tplus_is_caught_mutation_228(cap, small_hp, monkeypatch):
    """Мутант «эмбарго 1 вместо 22» (№ 228): обучение по году даты — пары декабря с t⁺ в январе якоря входят в обучение, порча их целей меняет прогноз."""
    real = calc.blocks

    def by_year(ctx, valid, A, shift):
        tr, va = real(ctx, valid, A, shift)
        return np.flatnonzero((ctx.year < A - 1) & valid), va

    def dec_pairs_ignored() -> bool:
        cx = synth()
        cx.y = np.where((cx.year == 2019) & (cx.tp > np.datetime64(calc.cut(2019, 0))), cx.y * 7.0, cx.y)  # пары декабря 2019, закрытые в январе 2020
        return bool(np.array_equal(fc(synth(), cfg(cap=cap)), fc(cx, cfg(cap=cap))))

    assert dec_pairs_ignored()
    monkeypatch.setattr(calc, "blocks", by_year)
    assert not dec_pairs_ignored()


def test_shift_forward_is_refused():
    with pytest.raises(ValueError):
        calc.cut(2020, -1)


def test_candidate_series_use_the_declared_anchor_schedule():
    assert sorted({calc.anchor(y, S.BASE_CFG.refit) for y in range(2017, 2026)}) == [2017, 2019, 2021, 2023, 2025]


def test_real_series_dates_within_cut():
    """Реальные ряды листа: ни одной даты ≥ 2026-03-02; ряды dev — только 2017–2021, добавка — только 2022–2025."""
    fs = sorted(glob.glob(str(data.ROOT / "data/regen/gl3v/T2/T2S7.*.parquet")))
    assert fs, "рядов листа нет"
    for p in fs:
        d = pd.read_parquet(p, columns=["date"])["date"]
        assert d.max() < pd.Timestamp("2026-03-02"), p
        if "_dev_" in p:
            assert d.min() >= pd.Timestamp("2017-01-01") and d.max() <= pd.Timestamp("2021-12-31"), p
        if "_add_" in p:
            assert d.min() >= pd.Timestamp("2022-01-01"), p
