"""st27 (К8-Л3): base_margin строки = `opora` её (бумага, дата) из ряда `load_opora` — один и тот же на обучении, валидации и прогнозе. Известный ответ — независимое чтение файла ряда.
Мутанты (патч `setup`): (а) опора обучающих строк — регрессия, оценённая на этих же строках; (б) опора валидации и прогноза сдвинута на день. Оба обязаны быть пойманы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st27_helpers import COLS, GRID, NS, STAGE, Spy, patch_setup, ryad_map, set_base, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import st27_cell as C


def run_cells(world, monkeypatch, h=5, year=2018):
    spy = Spy(monkeypatch, world.full[h], h)
    C.tune_cell(world.full[h], STAGE, "BBB", h, year, COLS, GRID, 1, NS, True)
    C.final_cell(world.full[h], "T12_25k12", "BBB", h, year, COLS, GRID, 0, NS[-1], 1, True)
    return spy


@pytest.mark.parametrize("h", [1, 5, 22])
def test_prepare_opora_equals_ryad_file(world, h):
    f = world.full[h]
    want = ryad_map(world, h).reindex(pd.MultiIndex.from_frame(f[["ticker", "date"]])).to_numpy()
    assert np.array_equal(f["opora"].to_numpy(), want, equal_nan=True)
    assert len(f) == len(world.panel) and f["opora"].notna().sum() > 0.8 * len(f)


@pytest.mark.parametrize("h,year", [(1, 2018), (5, 2018), (22, 2019)])
def test_cell_base_margin_is_ryad_on_train_val_and_test(world, monkeypatch, h, year):
    assert run_cells(world, monkeypatch, h, year).base_equals_ryad(world)


def test_mutant_regression_on_train_rows_is_caught(world, monkeypatch):
    def mut(c):
        X = np.c_[np.ones(len(c.bm)), c.bm]
        coef = np.linalg.lstsq(X[c.tr], c.y[c.tr], rcond=None)[0]  # опора = регрессия на строках обучения этой же ячейки
        return set_base(c, X @ coef)
    patch_setup(monkeypatch, mut)
    assert not run_cells(world, monkeypatch).base_equals_ryad(world)


def test_mutant_val_and_test_opora_shifted_by_a_day_is_caught(world, monkeypatch):
    def mut(c):
        return set_base(c, pd.Series(c.bm).shift(1).to_numpy(), only=(c.va, c.te))
    patch_setup(monkeypatch, mut)
    assert not run_cells(world, monkeypatch).base_equals_ryad(world)


def test_mutant_check_is_not_vacuous_on_unmutated_cell(world, monkeypatch):
    spy = run_cells(world, monkeypatch)
    assert len(spy.rec) >= 4 and sum(r.label for r in spy.rec) >= 2  # обучающие и оценочные батчи есть
