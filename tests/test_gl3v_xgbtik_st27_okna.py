"""st27 (К8-Л3): окна и входы. (1) строки без опоры не входят в обучение и валидацию (мутант: попали); (2) лаг скачка во входах — прошлое (известный ответ — независимый сдвиг; мутант: лаг в будущее);
(3) в обучение (настройки — до года Y−1, итога — до года Y) не попадает строка с целью в прогнозном году (мутант: итог обучается и на строках года Y)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st27_helpers import COLS, GRID, NS, STAGE, TICKERS, Spy, patch_setup, set_base, world  # noqa: F401  (фикстура world)

import models_v2.gl3v.xgbtik.st25_k14 as K
from models_v2.gl3v.xgbtik import st25_synt as SY, st27_cell as C, windows

H5, YEAR = 5, 2018
JAN = pd.Timestamp(year=YEAR, month=1, day=1)
HOLE = (pd.Timestamp("2016-03-01"), pd.Timestamp("2016-06-30"))  # «дыра»: у этих строк BBB опоры нет


def holed(world):
    f = world.full[H5].copy()
    f.loc[(f["ticker"] == "BBB") & (f["date"] >= HOLE[0]) & (f["date"] <= HOLE[1]), "opora"] = np.nan
    return f


def run(world, monkeypatch, full):
    spy = Spy(monkeypatch, full, H5)
    C.tune_cell(full, STAGE, "BBB", H5, YEAR, COLS, GRID, 1, NS, True)
    C.final_cell(full, "T12_25k12", "BBB", H5, YEAR, COLS, GRID, 0, NS[-1], 1, True)
    return spy


def hole_rows_in(spy) -> int:
    n = 0
    for r in spy.rec:
        n += int(((r.keys["date"] >= HOLE[0]) & (r.keys["date"] <= HOLE[1])).sum())
    return n


def test_rows_without_opora_are_not_in_training_or_validation(world, monkeypatch):
    spy = run(world, monkeypatch, holed(world))
    assert hole_rows_in(spy) == 0 and all(np.isfinite(r.bm).all() for r in spy.rec)
    c = C.setup(holed(world), "BBB", H5, YEAR, COLS)
    assert (c.m["tune_train"] & ~c.tr).sum() > 50 and not c.tr[c.df["opora"].isna().to_numpy()].any()  # дыра в окне есть (не пустая проверка)


def test_mutant_rows_without_opora_in_training_is_caught(world, monkeypatch):
    def mut(c):
        c.tr, c.fin = c.m["tune_train"] & np.isfinite(c.y), c.m["final_train"] & np.isfinite(c.y)  # без условия «опора есть»
        return set_base(c, np.nan_to_num(c.bm, nan=0.0))
    patch_setup(monkeypatch, mut)
    assert hole_rows_in(run(world, monkeypatch, holed(world))) > 0


def independent_lag(p: pd.DataFrame, k: int) -> np.ndarray:
    return np.concatenate([np.r_[np.full(k, np.nan), g["jump"].to_numpy()[:-k]] for _, g in p.groupby("ticker", sort=False)])


@pytest.mark.parametrize("k", K.LAGS)
def test_jump_lags_are_past_known_answer(world, k):
    assert np.array_equal(world.comps[f"j{k}"].to_numpy(), independent_lag(world.panel, k), equal_nan=True)
    assert np.array_equal(world.comps["j0"].to_numpy(), world.panel["jump"].to_numpy())


def test_future_data_does_not_change_inputs_before_cut(world):
    cut = "2018-01-01"
    q = C.base_comps(SY.perturb(world.panel, cut, 7.0))
    m = (world.panel["date"] < pd.Timestamp(cut)).to_numpy()
    assert all(np.array_equal(world.comps[c].to_numpy()[m], q[c].to_numpy()[m], equal_nan=True) for c in world.comps.columns)
    assert not np.array_equal(world.comps["j5"].to_numpy(), q["j5"].to_numpy(), equal_nan=True)  # после даты входы меняются (контроль)


def test_mutant_jump_lag_into_future_is_caught(world, monkeypatch):
    monkeypatch.setattr(K, "jump_lag", lambda p, k: p.groupby("ticker", sort=False)["jump"].shift(-k).to_numpy(dtype=float))
    comps = C.base_comps(world.panel)
    assert not np.array_equal(comps["j5"].to_numpy(), independent_lag(world.panel, 5), equal_nan=True)
    cut = "2018-01-01"
    q = C.base_comps(SY.perturb(world.panel, cut, 7.0))
    m = (world.panel["date"] < pd.Timestamp(cut)).to_numpy()
    assert not np.array_equal(comps["j5"].to_numpy()[m], q["j5"].to_numpy()[m], equal_nan=True)  # будущее влияет на вход прошлого


def max_train_target(spy) -> pd.Timestamp:
    return max(r.tp.max() for r in spy.rec if r.label)


def test_training_targets_close_before_forecast_year(world, monkeypatch):
    spy = run(world, monkeypatch, world.full[H5])
    labelled = [r for r in spy.rec if r.label]
    assert max_train_target(spy) < JAN and min(r.tp.max() for r in labelled) < pd.Timestamp(year=YEAR - 1, month=1, day=1)  # итог — до года Y, настройка — до Y−1


def test_mutant_train_row_with_target_in_forecast_year_is_caught(world, monkeypatch):
    real = windows.split

    def split(date, tp, year, window):
        m = real(date, tp, year, window)
        m["final_train"] = m["final_train"] | (m["test"] & tp.notna().to_numpy())  # строки года Y с известной целью в обучении итога
        return m

    monkeypatch.setattr(windows, "split", split)
    spy = run(world, monkeypatch, world.full[H5])
    assert max_train_target(spy) >= JAN
