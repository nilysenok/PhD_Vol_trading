"""st27 (К8-Л3): известные ответы деревьев на синтетике. Цель = exp(опора + 0,7) − EPS: деревья с base_margin = опора обязаны найти постоянную поправку 0,7 (своя бумага, общие 17 → пул, T25xu25 — ровно
опора + 0,25·(ŷ деревьев − опора)). Доля 0,25 → 0,5 — мутант, пойманный независимым расчётом от `final_cell`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st27_helpers import COLS, GRID, TICKERS, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import consts, st27_cell as C, store

H5, YEAR, SHIFT, NS = 5, 2018, 0.7, (80, 160)


@pytest.fixture
def full(world):
    f = world.full[H5].copy()
    ok = f["opora"].notna() & f[f"y{H5}"].notna()
    f.loc[ok, f"y{H5}"] = np.exp(f.loc[ok, "opora"] + SHIFT) - consts.EPS
    return f


@pytest.fixture(autouse=True)
def cols(monkeypatch):
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))


def test_trees_find_constant_correction_own_ticker(full):
    rows, meta, _ = C.tune_cell(full, "T25k12_5", "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    base = full.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
    assert np.abs(rows["yhat"].to_numpy() - base - SHIFT).max() < 0.03 and meta["n_features"] == len(COLS)


def test_trees_find_constant_correction_pooled_17_style(full):
    cs = C.setup_all(full, "T25kv100_5", H5, YEAR, None, TICKERS)
    res = C.tune_group(cs, "T25kv100_5", H5, YEAR, GRID[1], ["BBB", "CCC"], 1, NS, True)
    for t, (rows, meta, _) in res.items():
        base = full.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
        assert np.abs(rows["yhat"].to_numpy() - base - SHIFT).max() < 0.03
        assert meta["n_pool_tickers"] == 3 and meta["n_pool_tune"] > meta["n_train_tune"] and meta["n_pool_final"] > meta["n_train_final"]


def u_and_source(full, tmp_path, w=None):
    rows, meta, _ = C.final_cell(full, "T12_25k12", "BBB", H5, YEAR, COLS, GRID, 1, NS[1], 1, True)
    store.save(rows, meta, "key-src", tmp_path)
    u, um, _ = (C.u_cell(full, "T25ku25", "BBB", H5, YEAR, None, tmp_path) if w is None else C.u_cell(full, "T25ku25", "BBB", H5, YEAR, None, tmp_path, w))
    return rows, u, um


def test_u25_is_opora_plus_quarter_of_trees(full, tmp_path):
    rows, u, um = u_and_source(full, tmp_path)
    base = full.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
    np.testing.assert_allclose(u["yhat"].to_numpy(), base + 0.25 * (rows["yhat"].to_numpy() - base), rtol=1e-6, atol=1e-9)
    assert um["w"] == 0.25 and um["source_key"] == "key-src" and len(u) == len(rows)
    assert np.abs(u["yhat"].to_numpy() - base - 0.25 * SHIFT).max() < 0.03


def test_mutant_share_half_instead_of_quarter_is_caught(full, tmp_path):
    rows, u, _ = u_and_source(full, tmp_path, w=0.5)
    base = full.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
    assert not np.allclose(u["yhat"].to_numpy(), base + 0.25 * (rows["yhat"].to_numpy() - base), rtol=1e-6, atol=1e-9)


def test_mutant_share_constant_in_package_is_caught(tmp_path, full):
    pkg = H.mutant(tmp_path, "st27_stages.py", "W_U = 0.25", "W_U = 0.5")
    assert H.mod(pkg, "st27_stages").W_U == 0.5 != 0.25 == C.W_U  # пакет с мутантом отличим от боевого по доле; ячейка берёт долю из st27_stages
    assert C.u_cell.__defaults__[-1] == 0.25


@pytest.fixture
def no_early(full):
    """У BBB опоры нет до 2016 года (как у h22 IRAO, MTSS в 2015): для якоря 2017 обучающих строк модели настройки у неё нет."""
    f = full.copy()
    f.loc[(f["ticker"] == "BBB") & (f["date"] < pd.Timestamp("2016-01-01")), "opora"] = np.nan
    return f


def test_empty_tune_window_own_cell_stops_group_and_zero_go_on(no_early):
    with pytest.raises(ValueError, match="пустое окно"):
        C.tune_cell(no_early, "T25k12_5", "BBB", H5, 2017, COLS, [GRID[1]], 1, NS, True)  # своя модель не строится — стоп по ячейке
    rows, meta, _ = C.zero_cell(no_early, "T25k_0", "BBB", H5, 2017)
    assert len(rows) and meta["n_train_tune"] == 0
    cs = C.setup_all(no_early, "T25kv100_5", H5, 2017, None, TICKERS)
    res = C.tune_group(cs, "T25kv100_5", H5, 2017, GRID[1], list(TICKERS), 1, NS, True)
    assert meta["n_val"] > 0 and len(res["BBB"][0]) and res["BBB"][1]["n_train_tune"] == 0 and res["AAA"][1]["n_pool_tune"] == res["AAA"][1]["n_train_tune"] + res["CCC"][1]["n_train_tune"]
    assert np.isfinite(res["BBB"][0]["yhat"]).all() and len(res["BBB"][1]["qlike_val"]) == len(NS)  # кривая бумаги без своих обучающих строк — по общей модели


def test_dec_rows_without_target_are_forecast_by_trees(full):
    rows, meta, _ = C.tune_cell(full, "T25k12_5", "BBB", H5, 2020, COLS, [GRID[1]], 1, NS, True)
    assert meta["n_test_no_target"] == H5 and rows["yhat"].notna().all() and int(rows["rv"].isna().sum()) == H5
