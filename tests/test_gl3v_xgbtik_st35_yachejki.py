"""st35 (К11-Л2): производные ячейки T28ob{u} / T28ov{u} на синтетике с известными ответами (деревья переобучаются в точке json источника — без нового выбора).
u = 100 без запрета на выходных побитно равна ячейке деревьев (yhat, s²-обуч., s²-вал., остатки); с запретом — отличается только строками сб/вс, где ŷ = опора; доля 0,25 — в логарифме, свои s² и остатки;
источник без обучающих строк (`no_train`) — опора; общие деревья — те же модели для 17 бумаг, что у источника. Мутант (пойман): в обучение попала строка с целью в прогнозном году."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st35_helpers import COLS, GRID, NS, STAGE, TICKERS, patch_setup, reg, with_weekends, world  # noqa: F401  (фикстуры world, reg)

from models_v2.gl3v.xgbtik import cell, st29_cell as C, st29_group as G, st35_derive as D, store

H5, YEAR = 5, 2018


@pytest.fixture(autouse=True)
def cols(monkeypatch, reg):  # noqa: F811
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "load_per_year", lambda *a, **k: {})
    monkeypatch.setattr(G, "pick_multi", lambda per_year: (1, NS[1], 0.0))


def base_of(f: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    return f.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()


def own_source(f, tmp_path, year=YEAR):
    rows, meta, res = C.final_cell(f, STAGE["multi"], "BBB", H5, year, COLS, GRID, 1, NS[1], 1, True)
    store.save(rows, meta, "key-src", tmp_path)
    return rows, res


def common_source(f, tmp_path, year=YEAR) -> dict:
    cs = G.setup_all(f, STAGE["gmulti"], H5, year, None, TICKERS)
    out = G.final_group(cs, STAGE["gmulti"], H5, year, GRID, list(TICKERS), 1, tmp_path, True)
    for t, (rows, meta, _) in out.items():
        store.save(rows, meta, f"key-{t}", tmp_path)
    return out


def weekend_of(rows: pd.DataFrame) -> np.ndarray:
    return rows["date"].dt.weekday.to_numpy() >= 5


def test_own_u100_without_ban_is_tree_cell_bitwise(world, tmp_path):
    f = world.full[H5]
    src, res = own_source(f, tmp_path)
    d = D.own_cells(f, "p1", "BBB", H5, YEAR, None, tmp_path, ban=False)[STAGE["b"].format(u=100)]
    np.testing.assert_array_equal(d[0]["yhat"].to_numpy(), src["yhat"].to_numpy())
    assert d[0]["s2_tr"].iloc[0] == src["s2_tr"].iloc[0] and d[0]["s2_val"].iloc[0] == src["s2_val"].iloc[0]
    pd.testing.assert_frame_equal(d[2], res, check_exact=True, check_dtype=False)  # float32 → float64 значения не меняет
    assert d[1]["u"] == 100 and d[1]["source_key"] == "key-src" and d[1]["link"] == "l" and d[1]["opora"] == "p1" and d[1]["no_train"] is False


def test_own_weekend_rows_are_opora_even_at_u100_and_rest_equals_trees(world, tmp_path):
    f = with_weekends(world.full[H5], YEAR)
    src, _ = own_source(f, tmp_path)
    rows, meta, _ = D.own_cells(f, "p1", "BBB", H5, YEAR, None, tmp_path)[STAGE["b"].format(u=100)]
    wk = weekend_of(rows)
    assert wk.sum() >= 5 and meta["n_test_weekend"] == int(wk.sum())
    np.testing.assert_array_equal(rows["yhat"].to_numpy()[wk], base_of(f, rows)[wk])
    np.testing.assert_array_equal(rows["yhat"].to_numpy()[~wk], src["yhat"].to_numpy()[~wk])
    assert (src["yhat"].to_numpy()[wk] != base_of(f, rows)[wk]).any()  # у деревьев на этих строках поправка не нулевая: запрет что-то меняет


def test_own_u25_is_quarter_in_log_with_own_s2_and_residuals(world, tmp_path):
    f = world.full[H5]
    src, res = own_source(f, tmp_path)
    cells = D.own_cells(f, "p1", "BBB", H5, YEAR, None, tmp_path)
    r25, m25, o25 = cells[STAGE["b"].format(u=25)]
    bm = base_of(f, src)
    np.testing.assert_allclose(r25["yhat"].to_numpy(), 0.75 * bm + 0.25 * src["yhat"].to_numpy(), rtol=0, atol=1e-6)
    yva = 0.75 * base_of(f, res) + 0.25 * res["yhat"].to_numpy()  # независимо: остатки валидации источника + опора ряда
    np.testing.assert_allclose(o25["yhat"].to_numpy(), yva, rtol=0, atol=1e-6)
    np.testing.assert_allclose(r25["s2_val"].iloc[0], cell._var(res["rv"].to_numpy(), res["y"].to_numpy(), yva), rtol=1e-6)
    assert r25["s2_val"].iloc[0] != cells[STAGE["b"].format(u=100)][0]["s2_val"].iloc[0] and m25["w"] == 0.25
    assert [cells[STAGE["b"].format(u=u)][1]["u"] for u in (25, 50, 75, 100)] == [25, 50, 75, 100]


def test_common_u100_without_ban_equals_group_cell_and_weekends_are_opora(world, tmp_path):
    f = with_weekends(world.full[H5], YEAR)
    src = common_source(f, tmp_path)
    free = D.common_cells(f, "p1", H5, YEAR, None, list(TICKERS), tmp_path, False, TICKERS)
    ban = D.common_cells(f, "p1", H5, YEAR, None, list(TICKERS), tmp_path, True, TICKERS)
    for t in TICKERS:
        k = STAGE["v"].format(u=100)
        np.testing.assert_array_equal(free[t][k][0]["yhat"].to_numpy(), src[t][0]["yhat"].to_numpy())
        assert free[t][k][0]["s2_tr"].iloc[0] == src[t][0]["s2_tr"].iloc[0] and free[t][k][0]["s2_val"].iloc[0] == src[t][0]["s2_val"].iloc[0]
        pd.testing.assert_frame_equal(free[t][k][2], src[t][2], check_exact=True, check_dtype=False)
        rows = ban[t][k][0]
        wk = weekend_of(rows)
        np.testing.assert_array_equal(rows["yhat"].to_numpy()[wk], base_of(f, rows)[wk])
        np.testing.assert_array_equal(rows["yhat"].to_numpy()[~wk], src[t][0]["yhat"].to_numpy()[~wk])
        assert ban[t][STAGE["v"].format(u=25)][0]["s2_val"].iloc[0] != rows["s2_val"].iloc[0]


def test_no_train_source_gives_opora_without_trees(world, tmp_path):
    f = world.full[H5].copy()
    f.loc[(f["ticker"] == "BBB") & (f["date"] < pd.Timestamp("2016-01-01")), ["opora", "bm"]] = np.nan
    rows, meta, _ = C.own_cell(f, STAGE["multi"], "BBB", H5, 2017, COLS, GRID, 1, store.CELLS)
    store.save(rows, meta, "key-src", tmp_path)
    assert meta["no_train"] is True
    out = D.own_cells(f, "p1", "BBB", H5, 2017, None, tmp_path)
    for u in (25, 100):
        r, m, _ = out[STAGE["b"].format(u=u)]
        np.testing.assert_array_equal(r["yhat"].to_numpy(), base_of(f, r))
        assert m["no_train"] is True and m["n_estimators"] == 0


def test_mutant_target_in_forecast_year_in_training_is_caught(world, tmp_path, monkeypatch):
    f = world.full[H5]
    own_source(f, tmp_path)
    common_source(f, tmp_path)
    jy = pd.Timestamp(year=YEAR, month=1, day=1)
    fin_ok = lambda parts: all((p.c.df.loc[p.c.fin, f"tp{H5}"] < jy).all() for p in parts)  # noqa: E731
    parts = D.common_parts(f, "p1", H5, YEAR, None, tmp_path, TICKERS)
    assert fin_ok(parts.values()) and fin_ok([C.tree_parts(f, STAGE["b"].format(u=25), "BBB", H5, YEAR, None, tmp_path)])

    def leak(c):
        c.fin = c.fin | (c.m["test"] & c.df["opora"].notna().to_numpy() & np.isfinite(c.rv))
        return c

    patch_setup(monkeypatch, leak)
    orig = G.setup
    monkeypatch.setattr(G, "setup", lambda *a, **k: leak(orig(*a, **k)))
    assert not fin_ok(D.common_parts(f, "p1", H5, YEAR, None, tmp_path, TICKERS).values())
