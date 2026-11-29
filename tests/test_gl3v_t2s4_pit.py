"""T2S4: PIT переобучения (модель якоря не видит цели с t⁺ после 31.12.(A−1)), блок ES вне обучения (№ 99), якоря, глубина доходит до модели, состав входов."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2s4 import calc

TREES = 25


def synth(seed: int = 0, h: int = 22) -> C.Ctx:
    """Синтетическая панель 2013–2025: 3 бумаги, ≈ 100 строк в год на бумагу, t⁺ = дата + 5 суток; 8 столбцов HARJ_D0."""
    rng = np.random.default_rng(seed)
    dates = np.concatenate([pd.date_range(f"{y}-01-02", f"{y}-12-20", periods=100).values for y in range(2013, 2026)])
    n = len(dates) * 3
    cx = C.Ctx.__new__(C.Ctx)
    cx.date = np.tile(dates, 3).astype("datetime64[ns]")
    cx.tp = cx.date + np.timedelta64(5, "D")
    cx.year = pd.DatetimeIndex(cx.date).year.to_numpy()
    cx.ticker = np.repeat(np.array(["A", "B", "C"]), len(dates))
    cx.cols = list(data.HARJ_D0)
    cx.X = np.exp(rng.normal(-1, 0.5, size=(n, 8))).astype(np.float32)
    cx.y = np.exp(0.7 * np.log(cx.X[:, cx.cols.index("rv_m0")]) + 0.05 * rng.normal(size=n))
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, cx.cols.index("rv_m0")].astype(float), n, h
    return cx


def cfg(**kw) -> calc.Cfg:
    return calc.Cfg(**{**dict(h=22, cols="F1", depth=3, cap=TREES, fixed=None, refit=2, seeds=(42,)), **kw})


@pytest.fixture(autouse=True)
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.2, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def _fc(cx, c, years) -> pd.DataFrame:
    return calc.series(cx, c, 42, years)[0].sort_values(["date", "ticker"], ignore_index=True)


def _corrupt(cx, after: str):
    bad = synth()
    bad.y = np.where(cx.tp > np.datetime64(after), cx.y * 7.0, cx.y)
    return bad


def test_anchor_schedule():
    assert [calc.anchor(y, 2) for y in range(2017, 2026)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025]
    assert all(calc.anchor(y, 1) == y for y in range(2017, 2026))


@pytest.mark.parametrize("kw", [{"refit": 1}, {"refit": 2}, {"fixed": 20, "refit": 2}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor_year_start(kw):
    """Цели пар с t⁺ после 31.12.(A−1) не меняют прогнозы лет якорного окна [A, A+k−1] (A = 2021, k = 2)."""
    cx, c = synth(), cfg(**kw)
    years = (2021, 2022) if c.refit == 2 else (2021,)
    assert np.array_equal(_fc(cx, c, years)["F"].to_numpy(), _fc(_corrupt(cx, "2020-12-31"), c, years)["F"].to_numpy())


def test_power_corrupting_closed_training_pairs_changes_forecast():
    cx = synth()
    for c in (cfg(), cfg(fixed=20)):
        assert not np.array_equal(_fc(cx, c, (2021,))["F"].to_numpy(), _fc(_corrupt(cx, "2018-12-31"), c, (2021,))["F"].to_numpy())


def test_es_block_inside_training_is_refused_mutation_99(monkeypatch):
    """Мутация (№ 99): блок ES (год A−1) вошёл в обучение (`tr = union(tr, es)`). Шаг обязан отказать."""
    cx = synth()
    _, valid = cx.target("abs")
    orig = cx.block
    monkeypatch.setattr(cx, "block", lambda b, v: (np.union1d(orig(b, v)[0], orig(b, v)[1]), orig(b, v)[1]))
    with pytest.raises(AssertionError):
        _fc(cx, cfg(refit=1), (2021,))


def test_future_anchor_is_refused_mutation(monkeypatch):
    """Мутация «якорь из будущего»: обучение с фиксированным n на всех парах, включая позже якоря."""
    cx = synth()
    monkeypatch.setattr(cx, "full", lambda A, v: np.flatnonzero(v))
    with pytest.raises(AssertionError):
        _fc(cx, cfg(fixed=20), (2021,))


def test_depth_reaches_model_leaves_bounded_by_two_pow_depth():
    """Мутант «глубина не передана в обучение»: число листьев дерева ≤ 2^глубина; при глубине 1 — ровно 2 листа на дерево (пни)."""
    cx = synth()
    _, valid = cx.target("abs")
    for d in (1, 3):
        c = cfg(depth=d, refit=1)
        m, n, inf = calc.fit_anchor(cx, calc.inputs(cx, c), cx.target("abs")[0], valid, c, 2021, 42)
        assert inf["leaves"] <= n * 2 ** d and (inf["leaves"] == 2 * n if d == 1 else inf["leaves"] > 2 * n)
        assert m.get_params()["max_depth"] == d


def test_inputs_one_column_rv_m0_not_eight():
    """Мутант «вернулись 8 входов»: у F1 ровно один столбец — rv_m0; у ALL — все."""
    cx = synth()
    X = calc.inputs(cx, cfg())
    assert X.shape == (cx.n, 1) and np.array_equal(X[:, 0], cx.X[:, cx.cols.index("rv_m0")])
    assert calc.inputs(cx, cfg(cols="ALL")).shape[1] == 8
