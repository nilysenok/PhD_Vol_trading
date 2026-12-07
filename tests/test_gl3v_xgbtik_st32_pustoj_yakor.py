"""st32 (К10-Л2): якорь без обучающих строк настройки у ВСЕХ бумаг (опоры с графиком k: опоры нет у 2015 года, на нём обучается модель настройки якоря 2017).
Известный ответ: общие деревья такого якоря — опора без деревьев (`no_train`, ŷ = опора побитно, как у своей бумаги); якорь без кривых в общий выбор точки не входит, якоря с кривыми — как прежде.
Без правила прежний код падает («нет кривых года 2017»); мутант «пустой год включён в выбор» пойман."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st32_helpers import COLS, GRID, NS, STAGE, TICKERS, reg, world  # noqa: F401  (фикстуры world, reg)

from models_v2.gl3v.xgbtik import consts, st29_cell as C, st29_group as G, st32_cell as K, store

H5 = 5


@pytest.fixture(autouse=True)
def cols(monkeypatch, reg):  # noqa: F811
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(K, "cols_for", lambda *a, **k: list(COLS), raising=False)


@pytest.fixture
def k_graph(world):
    """Как у опоры с графиком k: опоры нет у строк раньше 2016 года у всех бумаг."""
    f = world.full[H5].copy()
    f.loc[f["date"] < pd.Timestamp("2016-01-01"), ["opora", "bm"]] = np.nan
    return f


def opora_of_rows(f, rows) -> np.ndarray:
    return f.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()


def test_empty_pool_anchor_gives_opora_without_trees_for_every_ticker(k_graph):
    cs = G.setup_all(k_graph, STAGE["gtune"], H5, 2017, None, TICKERS)
    assert not any(c.tr.any() for c in cs.values())
    for stage in (STAGE["gtune"], STAGE["gmulti"]):
        res = K.run_group(k_graph, cs, stage, H5, 2017, GRID, list(TICKERS), 1, store.CELLS, True)
        assert set(res) == set(TICKERS)
        for t, (rows, meta, ost) in res.items():
            np.testing.assert_array_equal(rows["yhat"].to_numpy(), opora_of_rows(k_graph, rows))
            assert meta["no_train"] is True and meta["n_estimators"] == 0 and len(ost) > 0


def test_old_code_trains_silently_on_empty_pool_anchor(k_graph):
    """Без правила прежний код «обучает» деревья на пустом пуле (xgboost лишь предупреждает) и не помечает ячейку — правило делает это явным."""
    cs = G.setup_all(k_graph, STAGE["gtune"], H5, 2017, None, TICKERS)
    rows, meta, _ = G.tune_group(cs, STAGE["gtune"], H5, 2017, GRID[1], ["BBB"], 1, NS, True)["BBB"]
    assert meta["n_pool_tune"] == 0 and meta["no_train"] is False and meta["n_estimators"] > 0
    new = K.run_group(k_graph, cs, STAGE["gtune"], H5, 2017, GRID, ["BBB"], 1, store.CELLS, True)["BBB"][1]
    assert new["no_train"] is True and new["n_estimators"] == 0


def anchor_cells(f, tmp_path, stage_src: str, years=(2017, 2018)):
    """Ячейки источника общих деревьев по якорям (2017 — опора без деревьев, 2018 — с кривыми) в каталоге теста."""
    for y in years:
        cs = G.setup_all(f, stage_src, H5, y, None, TICKERS)
        res = K.run_group(f, cs, stage_src, H5, y, GRID, list(TICKERS), 1, tmp_path, True) if y == 2017 else G.tune_group(cs, stage_src, H5, y, GRID[0], list(TICKERS), 1, NS, True)
        for t, (rows, meta, _) in res.items():
            store.save(rows, meta, "k", tmp_path)


def test_common_choice_skips_year_without_curves_and_uses_the_rest(k_graph, tmp_path, monkeypatch):
    anchor_cells(k_graph, tmp_path, STAGE["gtune"])
    monkeypatch.setattr(C.data, "TICKERS", TICKERS)
    py = C.load_per_year(STAGE["gtune"], H5, 2018, [GRID[0]], tmp_path)
    assert py[2017]["curves"] == {} and len(py[2018]["curves"]) == 3  # у 2017 кривых нет
    with pytest.raises(ValueError, match="нет кривых года 2017"):
        G.run_group(G.setup_all(k_graph, STAGE["gmulti"], H5, 2018, None, TICKERS), STAGE["gmulti"], H5, 2018, [GRID[0]] * 33, ["BBB"], 1, tmp_path, True)  # прежний код
    with K.skip_empty_years():
        assert sorted(C.load_per_year(STAGE["gtune"], H5, 2018, [GRID[0]], tmp_path)) == [2018]
    assert sorted(C.load_per_year(STAGE["gtune"], H5, 2018, [GRID[0]], tmp_path)) == [2017, 2018]  # после выхода из блока — прежнее поведение


def test_mutant_empty_year_included_in_choice_is_caught(k_graph, tmp_path, monkeypatch):
    """Мутант: `skip_empty_years` ничего не отфильтровывает — выбор падает на пустом годе (тест выше этого не допускает)."""
    anchor_cells(k_graph, tmp_path, STAGE["gtune"])
    monkeypatch.setattr(C.data, "TICKERS", TICKERS)
    monkeypatch.setattr(K, "skip_empty_years", __import__("contextlib").nullcontext)
    own = K.own_cell
    with pytest.raises(ValueError, match="нет кривых года 2017"):
        from models_v2.gl3v.xgbtik.st6_pick import pick_multi
        pick_multi(C.load_per_year(STAGE["gtune"], H5, 2018, [GRID[0]], tmp_path))
    assert own is K.own_cell


def test_own_cell_multi_on_k_graph_anchor_2018_uses_anchor_2018_only(k_graph, tmp_path, monkeypatch):
    monkeypatch.setattr(C.data, "TICKERS", TICKERS)
    for y in (2017, 2018):
        for t in TICKERS:
            rows, meta, _ = K.own_cell(k_graph, STAGE["tune"], t, H5, y, None, [GRID[0]], 1, tmp_path, True)
            store.save(rows, meta, "k", tmp_path)
    assert json_meta(tmp_path, STAGE["tune"], "BBB", 2017)["no_train"] is True and json_meta(tmp_path, STAGE["tune"], "BBB", 2018)["no_train"] is False
    rows, meta, _ = K.own_cell(k_graph, STAGE["multi"], "BBB", H5, 2018, None, [GRID[0]], 1, tmp_path, True)
    assert meta["anchors"] == [2018] and meta["n_estimators"] in consts.NS and meta["no_train"] is False
    r17, m17, _ = K.own_cell(k_graph, STAGE["multi"], "BBB", H5, 2017, None, [GRID[0]], 1, tmp_path, True)
    np.testing.assert_array_equal(r17["yhat"].to_numpy(), opora_of_rows(k_graph, r17))
    assert m17["no_train"] is True


def json_meta(root, stage, t, y) -> dict:
    import json
    return json.loads(store.paths(stage, t, H5, y, root)[1].read_text())
