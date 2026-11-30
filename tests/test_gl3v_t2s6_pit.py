"""T2S6: PIT обучения (№ 228: эмбарго по t⁺, не по году даты), блок ES вне обучения (№ 99), сдвиг даты переоценки только назад; синтетика с t⁺ = дата + 22 суток."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import pytest

from gl3v_t2s6_helpers import cfg, synth
from models_v2.gl3v.common import data
from models_v2.gl3v.t2s6 import calc


@pytest.fixture(autouse=True)
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def fc(cx, c, years=(2021,)):
    return calc.series(cx, c, 42, years)[0].sort_values(["date", "ticker"], ignore_index=True)["F"].to_numpy()


def corrupt(after: str):
    cx = synth()
    cx.y = np.where(cx.tp > np.datetime64(after), cx.y * 7.0, cx.y)
    return cx


def ignores_targets_after(c, after: str) -> bool:
    return bool(np.array_equal(fc(synth(), c), fc(corrupt(after), c)))


@pytest.mark.parametrize("kw", [{}, {"fixed": 20}, {"shift": 1}, {"shift": 3}, {"fixed": 20, "shift": 1}])
def test_forecasts_ignore_targets_with_tplus_after_shifted_cut(kw):
    """Якорь 2021: ES-блок — год 2020, t⁺ ≤ cut(2020); обучение — t⁺ ≤ cut(2019); фиксированные деревья — t⁺ ≤ cut(2020). Порча целей после границы прогнозов не меняет."""
    c = cfg(**kw)
    assert ignores_targets_after(c, str(calc.cut(2020, c.shift))[:10])


def test_power_corrupting_targets_before_cut_changes_forecast_and_shift_matters():
    """Мощность: порча закрытых пар меняет прогноз; сдвиг на месяц делает пары последнего месяца недоступными (мутант «сдвиг не учтён» ловится)."""
    assert not ignores_targets_after(cfg(), "2018-12-31")
    last_month = "2020-11-30"  # у сдвига 1 граница 30.11.2020; без сдвига пары t⁺ в декабре 2020 в блоке ES
    assert not ignores_targets_after(cfg(shift=0), last_month)
    assert ignores_targets_after(cfg(shift=1), last_month)


def test_shift_mutation_ignored_is_caught(monkeypatch):
    """Мутант: `cut` игнорирует сдвиг — сдвинутая спецификация перестаёт ограждать последний месяц, свойство нарушается."""
    monkeypatch.setattr(calc, "cut", lambda year, shift: np.datetime64(f"{int(year)}-12-31"))
    assert not ignores_targets_after(cfg(shift=1), "2020-11-30")


def test_shift_forward_is_refused():
    with pytest.raises(ValueError):
        calc.cut(2020, -1)
    with pytest.raises(ValueError):
        fc(synth(), cfg(shift=-1))


def test_es_block_inside_training_is_refused_mutation_99(monkeypatch):
    """Мутант (№ 99): граница обучения совпадает с границей блока ES — блок попадает в обучение; сборка блоков отказывает."""
    monkeypatch.setattr(calc, "cut", lambda year, shift: np.datetime64(f"{int(year) + 1}-12-31"))
    with pytest.raises(AssertionError):
        fc(synth(), cfg())


def test_training_by_year_of_date_instead_of_tplus_is_caught_mutation_228(monkeypatch):
    """Мутант «эмбарго 1 вместо 22» (№ 228): обучение по году даты, пары декабря с t⁺ в январе якоря входят в обучение — порча их целей меняет прогноз."""
    real = calc.blocks

    def by_year(ctx, valid, A, shift):
        tr, va = real(ctx, valid, A, shift)
        return np.flatnonzero((ctx.year < A - 1) & valid), va

    def dec_pairs_ignored() -> bool:
        cx = synth()
        cx.y = np.where((cx.year == 2019) & (cx.tp > np.datetime64(calc.cut(2019, 0))), cx.y * 7.0, cx.y)  # пары декабря 2019, закрытые в январе 2020
        return bool(np.array_equal(fc(synth(), cfg()), fc(cx, cfg())))

    assert dec_pairs_ignored()
    monkeypatch.setattr(calc, "blocks", by_year)
    assert not dec_pairs_ignored()


def test_fixed_trees_exact_without_es_and_all_closed_pairs_in_training():
    cx = synth()
    t, valid = cx.target("abs")
    m, n, inf = calc.fit_anchor(cx, cx.X, t, valid, cfg(fixed=20), 2021, 42)
    assert n == 20 == inf["trees"] == m.get_booster().num_boosted_rounds()
    _, n_es, _ = calc.fit_anchor(cx, cx.X, t, valid, cfg(cap=300), 2021, 42)
    assert n_es < 300  # у ES число деревьев выбрано по блоку


def test_fixed_training_after_anchor_is_refused(monkeypatch):
    """Мутант: фиксированные деревья обучаются на парах до конца следующего года — отказ."""
    monkeypatch.setattr(calc, "cut", lambda year, shift: np.datetime64(f"{int(year) + 2}-12-31"))
    with pytest.raises(AssertionError):
        fc(synth(), cfg(fixed=20))


def test_anchor_schedule_is_every_two_years():
    assert sorted({calc.anchor(y, 2) for y in range(2017, 2026)}) == [2017, 2019, 2021, 2023, 2025]


def test_overwrite_refused(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        calc.refuse_overwrite([f])
    with pytest.raises(SystemExit):
        calc.compute(cfg(seeds=(42,)), [f], (2021,), {})


def test_real_series_dates_within_cut():
    """Реальные ряды листа: ни одной даты ≥ 2026-03-02; ряды dev — только 2017–2021 (строгое окно разработки)."""
    fs = sorted(glob.glob(str(data.ROOT / "data/regen/gl3v/T2/T2S6.*.parquet")))
    assert fs, "рядов листа нет"
    for p in fs:
        d = pd.read_parquet(p, columns=["date"])["date"]
        assert d.max() < pd.Timestamp("2026-03-02"), p
        if "_dev_" in p:
            assert d.min() >= pd.Timestamp("2017-01-01") and d.max() <= pd.Timestamp("2021-12-31"), p
