"""T2S3: PIT переобучения и G120 (нет блока валидации, ES выключена, обучение на всех закрытых парах), блок ES вне обучения у D и R (№ 99), якоря R2, глубина и число деревьев доходят до модели."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2s3 import spec as S
from models_v2.gl3v.t2s4 import calc


def synth(seed: int = 0) -> C.Ctx:
    """Синтетическая панель 2013–2025: 3 бумаги, ≈ 100 строк в год на бумагу, t⁺ = дата + 1 сутки (h1); 8 столбцов."""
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
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, 2].astype(float), n, 1
    return cx


def cfg(**kw) -> calc.Cfg:
    return calc.Cfg(**{**dict(h=1, cols="ALL", depth=3, cap=25, fixed=None, refit=1, seeds=(42,)), **kw})


@pytest.fixture(autouse=True)
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.2, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def _fc(cx, c, years):
    return calc.series(cx, c, 42, years)[0].sort_values(["date", "ticker"], ignore_index=True)


def _corrupt(cx, after: str):
    bad = synth()
    bad.y = np.where(cx.tp > np.datetime64(after), cx.y * 7.0, cx.y)
    return bad


def test_g120_has_no_es_exact_tree_count_and_all_closed_pairs_in_training():
    """G120: ES выключена (число деревьев всегда ровно n, а не best_iteration), блок валидации выброшен в обучение: все пары t⁺ ≤ 31.12.(A−1), но ни одной после."""
    cx = synth()
    _, valid = cx.target("abs")
    c = cfg(fixed=20)
    m, n, inf = calc.fit_anchor(cx, calc.inputs(cx, c), cx.target("abs")[0], valid, c, 2021, 42)
    assert n == 20 and inf["trees"] == 20 and m.get_booster().num_boosted_rounds() == 20
    tr = cx.full(2021, valid)
    assert cx.tp[tr].max() <= np.datetime64("2020-12-31") and len(tr) == int((cx.tp <= np.datetime64("2020-12-31")).sum())
    assert 2020 in set(cx.year[tr])  # бывший блок ES (год A−1) в обучении G120


def test_mutant_es_left_on_in_g120_gives_other_tree_count(monkeypatch):
    """Мутант «у G120 ES остаётся включённой»: число деревьев ≠ 120/n при ES (best_iteration + 1 при patience 50 и потолке)."""
    cx = synth()
    _, valid = cx.target("abs")
    t = cx.target("abs")[0]
    c = cfg(fixed=None, cap=300, refit=1)
    _, n_es, _ = calc.fit_anchor(cx, calc.inputs(cx, c), t, valid, c, 2021, 42)
    assert n_es < 300  # ES остановилась раньше потолка: у ES число деревьев — не заданное
    _, n_fix, _ = calc.fit_anchor(cx, calc.inputs(cx, cfg(fixed=120)), t, valid, cfg(fixed=120), 2021, 42)
    assert n_fix == 120 and n_es != 120


@pytest.mark.parametrize("kw", [{"depth": 2}, {"fixed": 20}, {"refit": 2}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor(kw):
    cx, c = synth(), cfg(**kw)
    years = (2021, 2022) if c.refit == 2 else (2021,)
    assert np.array_equal(_fc(cx, c, years)["F"].to_numpy(), _fc(_corrupt(cx, "2020-12-31"), c, years)["F"].to_numpy())


def test_es_block_inside_training_is_refused_mutation_99(monkeypatch):
    cx = synth()
    orig = cx.block
    monkeypatch.setattr(cx, "block", lambda b, v: (np.union1d(orig(b, v)[0], orig(b, v)[1]), orig(b, v)[1]))
    with pytest.raises(AssertionError):
        _fc(cx, cfg(), (2021,))


def test_future_anchor_refused(monkeypatch):
    cx = synth()
    monkeypatch.setattr(cx, "full", lambda A, v: np.flatnonzero(v))
    with pytest.raises(AssertionError):
        _fc(cx, cfg(fixed=20), (2021,))


def test_r2_anchor_schedule_and_old_model_in_second_year():
    assert sorted({calc.anchor(y, 2) for y in range(2017, 2026)}) == [2017, 2019, 2021, 2023, 2025]
    cx = synth()
    a, b = _fc(cx, cfg(refit=2), (2021, 2022)), _fc(cx, cfg(refit=1), (2021, 2022))
    assert np.array_equal(a[a["step"] == 2021]["F"].to_numpy(), b[b["step"] == 2021]["F"].to_numpy())
    assert not np.array_equal(a[a["step"] == 2022]["F"].to_numpy(), b[b["step"] == 2022]["F"].to_numpy())  # якорь 2021 ≠ каждый год


def test_depth_and_trees_reach_model_meta():
    """Мутант «глубина или число деревьев не переданы»: параметры модели совпадают со спецификацией."""
    cx = synth()
    _, valid = cx.target("abs")
    t = cx.target("abs")[0]
    for c in (cfg(depth=2, fixed=17), cfg(depth=4, fixed=33)):
        m, n, inf = calc.fit_anchor(cx, calc.inputs(cx, c), t, valid, c, 2021, 42)
        assert m.get_params()["max_depth"] == c.depth and n == c.fixed == inf["trees"] and inf["leaves"] <= n * 2 ** c.depth
    assert S.cfg_of("D3").depth == 3 and S.cfg_of("G120").fixed == 120
