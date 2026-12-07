"""st32 (К10-Л2): ячейки ступеней T27* на синтетике с известными ответами (связь круга 8: метка ln(RV + EPS), base_margin = `opora` ряда, строки RV = 0 в обучении остаются).
T27o_0: ŷ = опора побитно, строки конца периода без цели сохранены; деревья видят base_margin РОВНО из ряда опоры; строки без опоры в обучение и валидацию не входят; бумага без обучающих строк настройки — опора без деревьев;
T27ou25 = опора + 0,25 · (деревья − опора); общие деревья. Мутанты (каждый пойман): base_margin из регрессии внутри ячейки; строки без опоры в обучении; доля 0,5 вместо 0,25;
строка с целью в прогнозном году в обучении (своя бумага и общие деревья)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st32_helpers import COLS, GRID, NS, STAGE, TICKERS, Spy, patch_setup, reg, ryad, world  # noqa: F401  (фикстуры world, reg)

from models_v2.gl3v.xgbtik import consts, st29_cell as C, st29_group as G, store

H5, YEAR = 5, 2018


@pytest.fixture(autouse=True)
def cols(monkeypatch, reg):  # noqa: F811
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "cols_for", lambda *a, **k: list(COLS))


def base_of(f: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    return f.set_index(["ticker", "date"])["opora"].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()


def test_zero_stage_equals_opora_bitwise_with_rows_without_target(world):
    rows, meta, _ = C.zero_cell(world.full[H5], STAGE["zero"], "BBB", H5, 2020)
    np.testing.assert_array_equal(rows["yhat"].to_numpy(), ryad(world, H5).reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy())
    assert meta["n_test_no_target"] > 0 and rows["rv"].isna().sum() == meta["n_test_no_target"] and meta["n_estimators"] == 0 and meta["no_train"] is False
    assert meta["opora"] == "lp62g" and meta["link"] == "l"


def test_link_is_log_label_and_rv_zero_rows_stay_in_training(world, monkeypatch):
    f = world.full[H5].copy()
    zero = (f["ticker"] == "BBB") & (f["date"] >= "2016-03-01") & (f["date"] < "2016-03-20")
    f.loc[zero, f"y{H5}"] = 0.0
    spy = Spy(monkeypatch, H5)
    C.tune_cell(f, STAGE["tune"], "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    want = f.set_index(["ticker", "date"])[f"y{H5}"].pipe(lambda s: np.log(s + consts.EPS))
    zkeys = set(map(tuple, f.loc[zero, ["ticker", "date"]].to_numpy()))
    seen = 0
    for r in spy.labeled():  # метка каждой строки обучения — ln(RV + EPS) её цели
        np.testing.assert_array_equal(r.label, want.reindex(pd.MultiIndex.from_frame(r.keys)).to_numpy())
        seen += sum(tuple(k) in zkeys for k in r.keys.to_numpy())
    assert seen > 0 and all(np.isfinite(r.label).all() for r in spy.labeled())  # строки RV = 0 в обучении (у связи q их бы отсеяли)


def test_trees_start_from_opora_series_exactly_on_every_dmatrix(world, monkeypatch):
    spy = Spy(monkeypatch, H5)
    C.tune_cell(world.full[H5], STAGE["tune"], "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    assert len(spy.rec) >= 3
    ry = ryad(world, H5)
    for r in spy.rec:
        np.testing.assert_array_equal(r.bm, ry.reindex(pd.MultiIndex.from_frame(r.keys)).to_numpy())  # base_margin строки = opora её (бумага, дата)


def test_mutant_regression_inside_cell_is_caught(world, monkeypatch):
    patch_setup(monkeypatch, lambda c: setattr(c, "bm", c.bm - np.nanmean(c.bm[c.tr])) or c)  # «регрессия внутри ячейки»: опора пересчитана по строкам обучения
    spy = Spy(monkeypatch, H5)
    C.tune_cell(world.full[H5], STAGE["tune"], "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    ry = ryad(world, H5)
    assert not all(np.array_equal(r.bm, ry.reindex(pd.MultiIndex.from_frame(r.keys)).to_numpy()) for r in spy.rec)


@pytest.fixture
def no_early(world):
    """У BBB опоры нет до 2016 года (как у h22 IRAO, MTSS в 2015): для якоря 2017 обучающих строк модели настройки у неё нет."""
    f = world.full[H5].copy()
    f.loc[(f["ticker"] == "BBB") & (f["date"] < pd.Timestamp("2016-01-01")), ["opora", "bm"]] = np.nan
    return f


def train_rows_have_opora(f) -> bool:
    c = C.setup(f, "BBB", H5, 2018, "l", COLS)
    has = c.df["opora"].notna().to_numpy()
    return bool((~has).any() and c.tr.any() and has[c.tr].all() and has[c.va].all() and has[c.fin].all())


def test_rows_without_opora_never_in_training_or_validation(no_early, monkeypatch):
    assert train_rows_have_opora(no_early)

    def leak(c):  # мутант: строки без опоры допущены в обучение (маска окна без условия «есть опора»)
        c.tr = c.m["tune_train"].copy()
        return c

    patch_setup(monkeypatch, leak)
    assert not train_rows_have_opora(no_early)


def test_no_train_cell_is_opora_without_trees(no_early, tmp_path):
    f = no_early
    assert not C.setup(f, "BBB", H5, 2017, "l", COLS).tr.any()
    rows, meta, res = C.tune_cell(f, STAGE["tune"], "BBB", H5, 2017, COLS, GRID, 1, NS, True)
    np.testing.assert_array_equal(rows["yhat"].to_numpy(), base_of(f, rows))
    assert meta["no_train"] is True and meta["n_estimators"] == 0 and meta["point"] is None and "qlike_val" not in meta and len(res) > 0
    r2, m2, _ = C.own_cell(f, STAGE["multi"], "BBB", H5, 2017, COLS, GRID, 1, store.CELLS)  # общий выбор не читается: опора без деревьев
    np.testing.assert_array_equal(r2["yhat"].to_numpy(), rows["yhat"].to_numpy())
    assert m2["no_train"] is True


def source_cell(f, tmp_path):
    rows, meta, _ = C.final_cell(f, STAGE["multi"], "BBB", H5, YEAR, COLS, GRID, 1, NS[1], 1, True)
    store.save(rows, meta, "key-src", tmp_path)
    return rows


def test_u25_is_opora_plus_quarter_of_trees(world, tmp_path):
    f = world.full[H5]
    src = source_cell(f, tmp_path)
    u, um, _ = C.u_cell(f, STAGE["u"], "BBB", H5, YEAR, None, tmp_path)
    bm = base_of(f, src)
    np.testing.assert_allclose(u["yhat"].to_numpy(), bm + 0.25 * (src["yhat"].to_numpy() - bm), rtol=1e-6, atol=1e-9)
    assert um["w"] == 0.25 and um["source_key"] == "key-src" and um["opora"] == "lp62g" and um["no_train"] is False


def test_mutant_share_half_is_caught(world, tmp_path):
    f = world.full[H5]
    src = source_cell(f, tmp_path)
    u, _, _ = C.u_cell(f, STAGE["u"], "BBB", H5, YEAR, None, tmp_path, w=0.5)
    bm = base_of(f, src)
    assert not np.allclose(u["yhat"].to_numpy(), bm + 0.25 * (src["yhat"].to_numpy() - bm), rtol=1e-6, atol=1e-9)
    assert C.u_cell.__defaults__[-1] == 0.25  # умолчание кода — 0,25


def test_group_pool_uses_each_tickers_opora_and_known_targets_only(world):
    jy = pd.Timestamp(year=YEAR, month=1, day=1)
    cs = G.setup_all(world.full[H5], STAGE["gtune"], H5, YEAR, None, TICKERS)
    assert all((c.df.loc[c.fin, f"tp{H5}"] < jy).all() and c.df.loc[c.fin, "opora"].notna().all() for c in cs.values())
    res = G.tune_group(cs, STAGE["gtune"], H5, YEAR, GRID[1], ["BBB"], 1, NS, True)
    rows, meta, _ = res["BBB"]
    assert meta["n_pool_tickers"] == 3 and meta["link"] == "l" and np.isfinite(rows["yhat"]).all() and len(rows) > 0


def test_mutant_target_in_forecast_year_in_pool_is_caught(world, monkeypatch):
    jy = pd.Timestamp(year=YEAR, month=1, day=1)

    def leak(c):
        c.fin = c.fin | (c.m["test"] & c.df["opora"].notna().to_numpy() & np.isfinite(c.rv))
        return c

    f = world.full[H5]
    ok = all((c.df.loc[c.fin, f"tp{H5}"] < jy).all() for c in G.setup_all(f, STAGE["gtune"], H5, YEAR, None, TICKERS).values())
    orig = G.setup
    monkeypatch.setattr(G, "setup", lambda *a, **k: leak(orig(*a, **k)))
    bad = all((c.df.loc[c.fin, f"tp{H5}"] < jy).all() for c in G.setup_all(f, STAGE["gtune"], H5, YEAR, None, TICKERS).values())
    assert ok and not bad
    own = C.setup(f, "BBB", H5, YEAR, "l", COLS)
    assert (own.df.loc[own.fin, f"tp{H5}"] < jy).all()  # свой кадр бумаги — только цели, закрытые до 01.01.Y
