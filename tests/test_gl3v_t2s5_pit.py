"""T2S5: PIT обучения (№ 228) и блок ES вне обучения (№ 99) на синтетике; группа входов доходит до модели; число деревьев без ES; якоря R2/R3; перезапись отказывает."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2s5 import calc


def synth(seed: int = 0) -> C.Ctx:
    """Синтетическая панель 2013–2025: 3 бумаги, ≈ 100 строк в год на бумагу, t⁺ = дата + 1 сутки; 8 столбцов HARJ_D0."""
    rng = np.random.default_rng(seed)
    dates = np.concatenate([pd.date_range(f"{y}-01-02", f"{y}-12-20", periods=100).values for y in range(2013, 2026)])
    n = len(dates) * 3
    cx = C.Ctx.__new__(C.Ctx)
    cx.date = np.tile(dates, 3).astype("datetime64[ns]")
    cx.tp = cx.date + np.timedelta64(1, "D")
    cx.year = pd.DatetimeIndex(cx.date).year.to_numpy()
    cx.ticker = np.repeat(np.array(["A", "B", "C"]), len(dates))
    cx.cols = list(data.HARJ_D0)
    cx.X = np.exp(rng.normal(-1, 0.5, size=(n, 8))).astype(np.float32)
    cx.y = np.exp(0.7 * np.log(cx.X[:, 0]) + 0.05 * rng.normal(size=n))
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, 2].astype(float), n, 5
    return cx


def cfg(**kw) -> calc.Cfg:
    return calc.Cfg(**{**dict(h=5, cols="F8", depth=3, cap=25, fixed=None, refit=1, hp="h0", seeds=(42,)), **kw})


@pytest.fixture(autouse=True)
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.2, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def fc(cx, c, years):
    return calc.series(cx, c, 42, years)[0].sort_values(["date", "ticker"], ignore_index=True)


def corrupt(cx, after: str):
    bad = synth()
    bad.y = np.where(cx.tp > np.datetime64(after), cx.y * 7.0, cx.y)
    return bad


@pytest.mark.parametrize("kw", [{}, {"fixed": 20}, {"refit": 2}, {"cols": "F4"}, {"cols": "F1", "cap": 10}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor(kw):
    cx, c = synth(), cfg(**kw)
    years = (2021, 2022) if c.refit == 2 else (2021,)
    assert np.array_equal(fc(cx, c, years)["F"].to_numpy(), fc(corrupt(cx, "2020-12-31"), c, years)["F"].to_numpy())


def test_power_corrupting_closed_pairs_changes_forecast():
    cx = synth()
    assert not np.array_equal(fc(cx, cfg(), (2021,))["F"].to_numpy(), fc(corrupt(cx, "2018-12-31"), cfg(), (2021,))["F"].to_numpy())


def test_es_block_inside_training_is_refused_mutation_99(monkeypatch):
    cx = synth()
    orig = cx.block
    monkeypatch.setattr(cx, "block", lambda b, v: (np.union1d(orig(b, v)[0], orig(b, v)[1]), orig(b, v)[1]))
    with pytest.raises(AssertionError):
        fc(cx, cfg(), (2021,))


def test_training_with_pairs_after_anchor_is_refused_mutation_228(monkeypatch):
    """Мутант «эмбарго по году даты, а не по t⁺»: в обучение входят пары с t⁺ после якоря."""
    cx = synth()
    monkeypatch.setattr(cx, "full", lambda A, v: np.flatnonzero(v))
    with pytest.raises(AssertionError):
        fc(cx, cfg(fixed=20), (2021,))
    orig = cx.block
    monkeypatch.setattr(cx, "block", lambda b, v: (np.flatnonzero(v), orig(b, v)[1]))
    with pytest.raises(AssertionError):
        fc(cx, cfg(), (2021,))


def test_group_columns_reach_model_and_dropped_columns_do_not_matter():
    """Мутант «группа входов не передана»: порча столбца вне группы не меняет прогноз, порча столбца группы — меняет."""
    cx, c = synth(), cfg(cols="F4")
    base = fc(cx, c, (2021,))["F"].to_numpy()
    for name, same in (("jump_lag22", True), ("jump_annualized", True), ("rv_w0", False)):
        bad = synth()
        j = bad.cols.index(name)
        bad.X[:, j] = np.roll(bad.X[:, j], 1000)
        assert np.array_equal(base, fc(bad, c, (2021,))["F"].to_numpy()) == same, name
    assert calc.input_idx(cx, c) == [cx.cols.index(x) for x in ("rv_d0", "rv_w0", "rv_m0", "jump")] or sorted(calc.input_idx(cx, c)) == sorted(cx.cols.index(x) for x in ("rv_d0", "rv_w0", "rv_m0", "jump"))


def test_fixed_trees_exact_without_es_and_all_closed_pairs_in_training():
    cx = synth()
    _, valid = cx.target("abs")
    c = cfg(fixed=20)
    m, n, inf = calc.fit_anchor(cx, cx.X, cx.target("abs")[0], valid, c, 2021, 42)
    assert n == 20 == inf["trees"] == m.get_booster().num_boosted_rounds()
    tr = cx.full(2021, valid)
    assert cx.tp[tr].max() <= np.datetime64("2020-12-31") and 2020 in set(cx.year[tr])
    _, n_es, _ = calc.fit_anchor(cx, cx.X, cx.target("abs")[0], valid, cfg(cap=300), 2021, 42)
    assert n_es < 300  # у ES число деревьев выбрано по блоку, не задано


def test_cap_depth_and_leaves_reach_meta():
    cx = synth()
    _, valid = cx.target("abs")
    t = cx.target("abs")[0]
    for c in (cfg(depth=1, cap=15), cfg(depth=2, fixed=17)):
        m, n, inf = calc.fit_anchor(cx, cx.X, t, valid, c, 2021, 42)
        assert m.get_params()["max_depth"] == c.depth and n <= (c.fixed or c.cap) and inf["leaves"] <= n * 2 ** c.depth and inf["leaves"] >= n


def test_anchor_schedule_r2_r3_and_old_model_in_later_year():
    assert sorted({calc.anchor(y, 2) for y in range(2017, 2026)}) == [2017, 2019, 2021, 2023, 2025]
    assert sorted({calc.anchor(y, 3) for y in range(2017, 2026)}) == [2017, 2020, 2023]
    cx = synth()
    a, b = fc(cx, cfg(refit=2), (2021, 2022)), fc(cx, cfg(refit=1), (2021, 2022))
    assert np.array_equal(a[a["step"] == 2021]["F"].to_numpy(), b[b["step"] == 2021]["F"].to_numpy())
    assert not np.array_equal(a[a["step"] == 2022]["F"].to_numpy(), b[b["step"] == 2022]["F"].to_numpy())


def test_overwrite_refused(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        calc.refuse_overwrite([f])
    with pytest.raises(SystemExit):
        calc.compute(cfg(seeds=(42,)), [f], (2021,), {})


def test_real_series_dates_within_cut():
    """Реальные ряды листа: ни одной даты ≥ 2026-03-02; ряды dev — только 2017–2021 (строгое окно разработки)."""
    import glob
    fs = sorted(glob.glob(str(data.ROOT / "data/regen/gl3v/T2/T2S5.*.parquet")))
    assert fs, "рядов листа нет"
    for p in fs:
        d = pd.read_parquet(p, columns=["date"])["date"]
        assert d.max() < pd.Timestamp("2026-03-02"), p
        if "_dev_" in p:
            assert d.min() >= pd.Timestamp("2017-01-01") and d.max() <= pd.Timestamp("2021-12-31"), p
