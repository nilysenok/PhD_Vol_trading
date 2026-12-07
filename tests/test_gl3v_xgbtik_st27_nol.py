"""st27 (К8-Л3): T25x_0 — прогноз равен ряду опоры побитно; строки года Y без цели (конец декабря) остаются в кадре (у прообразов отбрасывались). Мутанты: опора сдвинута на строку; строки без цели отброшены."""
from __future__ import annotations

import numpy as np
import pytest
from test_gl3v_xgbtik_st27_helpers import patch_setup, ryad_map, set_base, world  # noqa: F401  (фикстура world)

import pandas as pd
from models_v2.gl3v.xgbtik import st27_cell as C

STAGE0, YEAR = "T25k_0", 2020


def zero(world, h):
    return C.zero_cell(world.full[h], STAGE0, "BBB", h, YEAR)


def frame_equals_ryad(world, h) -> bool:
    rows, meta, _ = zero(world, h)
    want = ryad_map(world, h).reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
    return bool(len(rows) and np.array_equal(rows["yhat"].to_numpy(), want)) and bool(np.isfinite(rows["yhat"]).all())


@pytest.mark.parametrize("h", [1, 5, 22])
def test_zero_forecast_equals_opora_bitwise(world, h):
    assert frame_equals_ryad(world, h)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_rows_without_target_in_forecast_year_are_kept(world, h):
    rows, meta, _ = zero(world, h)
    no_y = rows["rv"].isna()
    assert int(no_y.sum()) == h == meta["n_test_no_target"] and rows.loc[no_y, "tdate"].isna().all()  # синтетическая панель кончается 30.12.2020: последние h строк без цели
    assert rows.loc[no_y, "date"].max() == world.panel["date"].max()


def test_mutant_opora_shifted_one_row_is_caught(world, monkeypatch):
    patch_setup(monkeypatch, lambda c: set_base(c, pd.Series(c.bm).shift(1).to_numpy()))
    rows, _, _ = C.zero_cell(world.full[5], STAGE0, "BBB", 5, YEAR)
    want = ryad_map(world, 5).reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
    assert not np.array_equal(rows["yhat"].to_numpy(), want)


def test_mutant_rows_without_target_dropped_is_caught(world, monkeypatch):
    real = C.setup

    def setup(full, ticker, h, year, cols, *a):
        return real(full[full[f"y{h}"].notna()], ticker, h, year, cols, *a)  # как у прообразов: только строки с целью

    monkeypatch.setattr(C, "setup", setup)
    rows, meta, _ = zero(world, 5)
    assert meta["n_test_no_target"] != 5 and int(rows["rv"].isna().sum()) == 0
