"""Р5-SIMPXGB: PIT переобучения (модель якоря не видит цели с t⁺ после 31.12.(A−1)), блок ES вне обучения (№ 99), якоря, отказ перезаписи ряда."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2s2 import calc, spec as S

TREES = 25


def synth(seed: int = 0) -> C.Ctx:
    """Синтетическая панель 2013–2025 без чтения данных: 3 бумаги, ≈ 100 строк в год на бумагу, t⁺ = дата + 5 суток."""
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
    cx.y = np.exp(0.7 * np.log(cx.X[:, 0]) + 0.05 * rng.normal(size=n))
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, 2].astype(float), n, 5
    return cx


def cfg(**kw) -> S.Cfg:
    return S.Cfg(**{**S.BASE[5].__dict__, "cap": TREES, "depth": 3, **kw})


@pytest.fixture(autouse=True)
def small_hp(monkeypatch):
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.2, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})


def _fc(cx, c, years) -> pd.DataFrame:
    return calc.series(cx, c, 42, years=years)[0].sort_values(["date", "ticker"], ignore_index=True)


def _corrupt(cx, after: str):
    bad = synth()
    bad.y = np.where(cx.tp > np.datetime64(after), cx.y * 7.0, cx.y)
    return bad


def test_anchor_schedule():
    assert [calc.anchor(y, 2) for y in range(2017, 2026)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025]
    assert [calc.anchor(y, 3) for y in (2017, 2019, 2020, 2022, 2023, 2025)] == [2017, 2017, 2020, 2020, 2023, 2023]
    assert all(calc.anchor(y, 1) == y for y in range(2017, 2026))


@pytest.mark.parametrize("kw", [{"refit": 1}, {"refit": 2}, {"fixed": 20, "refit": 2}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor_year_start(kw):
    """Цели пар с t⁺ после 31.12.(A−1) не меняют прогнозы лет якорного окна [A, A+k−1] (A = 2021, k = 2)."""
    cx, c = synth(), cfg(**kw)
    years = (2021, 2022) if c.refit == 2 else (2021,)
    ok = _fc(cx, c, years)
    same = _fc(_corrupt(cx, "2020-12-31"), c, years)
    assert np.array_equal(ok["F"].to_numpy(), same["F"].to_numpy())


def test_power_corrupting_closed_training_pairs_changes_forecast():
    """Мощность теста: порча целей закрытых пар (t⁺ в 2019) меняет и прогноз с ES, и прогноз с фиксированным n; порча «после якоря» — нет (см. выше)."""
    cx = synth()
    for c in (cfg(), cfg(fixed=20)):
        ok = _fc(cx, c, (2021,))
        assert not np.array_equal(ok["F"].to_numpy(), _fc(_corrupt(cx, "2018-12-31"), c, (2021,))["F"].to_numpy())


def test_model_of_older_anchor_is_used_in_second_year_of_window():
    """Мутация «переобучение каждый год» (якорь = Y) даёт иной прогноз 2022, чем модель якоря 2021 при refit 2."""
    cx = synth()
    a = _fc(cx, cfg(refit=2), (2021, 2022))
    b = _fc(cx, cfg(refit=1), (2021, 2022))
    assert np.array_equal(a[a["step"] == 2021]["F"].to_numpy(), b[b["step"] == 2021]["F"].to_numpy())
    assert not np.array_equal(a[a["step"] == 2022]["F"].to_numpy(), b[b["step"] == 2022]["F"].to_numpy())
    assert (a["trees"].to_numpy()[a["step"].to_numpy() == 2022] == a["trees"].to_numpy()[a["step"].to_numpy() == 2021][0]).all()


def test_es_block_inside_training_is_refused(monkeypatch):
    """Мутация (№ 99): в обучение попали пары блока ES (t⁺ ≤ 31.12.(A−1)). Шаг обязан отказать."""
    cx = synth()
    _, valid = cx.target("abs")
    va = cx.block(2020, valid)[1]
    monkeypatch.setattr(cx, "block", lambda b, v: (cx.full(b + 1, v), va))
    with pytest.raises(AssertionError):
        _fc(cx, cfg(), (2021,))
    monkeypatch.undo()


def test_fixed_n_training_after_anchor_is_refused(monkeypatch):
    cx = synth()
    monkeypatch.setattr(cx, "full", lambda A, v: np.flatnonzero(v))  # мутация: обучение на всех парах, включая будущие
    with pytest.raises(AssertionError):
        _fc(cx, cfg(fixed=20), (2021,))


def test_compute_refuses_without_registration_and_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(S.reestr, "read", lambda *a, **k: [])  # реестр пуст: расчёт без регистрации запрещён; боевой реестр не читается и не пишется
    with pytest.raises(SystemExit):
        calc.compute("F7", S.cfg_of(5, "F7"))
    monkeypatch.setattr(S, "registered", lambda k, c: None)
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(S, "paths", lambda k, h: [tmp_path / f"{k}_{s}.parquet" for s in S.SEEDS])
    (tmp_path / f"F7_{S.SEEDS[0]}.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit):
        calc.compute("F7", S.cfg_of(5, "F7"))
