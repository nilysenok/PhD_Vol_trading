"""st29 (К9-Л2): ячейки ступеней T26* на синтетике с известными ответами. T26s_0: ŷ = опора побитно; c: цель = exp(опора + 0,7) − EPS ⇒ c = 0,7 и ŷ = опора + 0,7 (без сдвига деревья за 4 шага не дошли бы);
q: ту же поправку находят деревья reg:gamma; общие деревья; T26szu25 = bm + 0,25·(деревья − bm); ячейка без обучающих строк настройки — опора без деревьев и вне общего выбора.
Мутанты (каждый пойман): доля 0,5 вместо 0,25; в обучение общих деревьев попала строка с целью в прогнозном году."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st29_helpers import COLS, GRID, TICKERS, NS, patch_setup, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import consts, st25_ryad as R, st29_cell as C, st29_group as G, st29_opora as OP, store

H5, YEAR, SHIFT = 5, 2018, 0.7


def shifted(world, link: str) -> pd.DataFrame:
    """Кадр с целью exp(опора + 0,7) − EPS (RV цели > 0) и пересчитанным сдвигом c."""
    f = world.full[(link, H5)].copy()
    ok = f["opora"].notna() & f[f"y{H5}"].notna()
    f.loc[ok, f"y{H5}"] = np.exp(f.loc[ok, "opora"] + SHIFT) - consts.EPS
    if link == "c":
        f["cshift"] = OP.shift_column(f, H5)
        f["bm"] = f["opora"] + f["cshift"]
    return f


def base_of(f: pd.DataFrame, rows: pd.DataFrame, col: str = "opora") -> np.ndarray:
    return f.set_index(["ticker", "date"])[col].reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()


@pytest.fixture(autouse=True)
def cols(monkeypatch):
    monkeypatch.setattr(C, "cols_for", lambda *a, **k: list(COLS))
    monkeypatch.setattr(G, "cols_for", lambda *a, **k: list(COLS))


def test_zero_stage_equals_opora_bitwise_with_rows_without_target(world):
    ry = R.load_opora("p1", H5, world.root).set_index(["ticker", "date"])["opora"]
    rows, meta, _ = C.zero_cell(world.full[("q", H5)], "T26k_0", "BBB", H5, 2020)
    np.testing.assert_array_equal(rows["yhat"].to_numpy(), ry.reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy())
    assert meta["n_test_no_target"] > 0 and rows["rv"].isna().sum() == meta["n_test_no_target"] and meta["n_estimators"] == 0 and meta["no_train"] is False


def test_c_cell_uses_shift_and_q_cell_trees_find_it(world):
    fc, fq = shifted(world, "c"), shifted(world, "q")
    rows, meta, _ = C.tune_cell(fc, "T26kc12_5", "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    # c = 0,7 уже в начальном приближении (у строк обучения 2015–2016 c = 0: деревья добирают остаток) — 2–4 деревья при шаге 0,09 без сдвига дали бы лишь ≈ 0,17
    assert np.abs(rows["yhat"].to_numpy() - base_of(fc, rows) - SHIFT).max() < 0.1 and meta["link"] == "c"
    rq, mq, _ = C.tune_cell(fq, "T26kq12_5", "BBB", H5, YEAR, COLS, [GRID[1]], 1, (150, 300), True)
    assert np.abs(rq["yhat"].to_numpy() - base_of(fq, rq) - SHIFT).max() < 0.1 and mq["link"] == "q"


def test_mutant_c_shift_not_applied_is_caught(world):
    f = shifted(world, "c")
    f["bm"] = f["opora"]  # сдвиг забыт
    rows, _, _ = C.tune_cell(f, "T26kc12_5", "BBB", H5, YEAR, COLS, [GRID[1]], 1, NS, True)
    assert np.abs(rows["yhat"].to_numpy() - base_of(f, rows) - SHIFT).max() > 0.3


@pytest.fixture
def no_early(world):
    """У BBB опоры нет до 2016 года (как у h22 IRAO, MTSS в 2015): для якоря 2017 обучающих строк модели настройки у неё нет."""
    out = {}
    for z in ("q", "c"):
        f = world.full[(z, H5)].copy()
        f.loc[(f["ticker"] == "BBB") & (f["date"] < pd.Timestamp("2016-01-01")), ["opora", "bm"]] = np.nan
        if z == "c":
            f["cshift"] = OP.shift_column(f, H5)
            f["bm"] = f["opora"] + f["cshift"]
        out[z] = f
    return out


@pytest.mark.parametrize("z", ["q", "c"])
def test_no_train_cell_is_opora_without_trees_with_shift_for_c(no_early, z):
    f = no_early[z]
    st = f"T26k{z}12_5"
    assert not C.setup(f, "BBB", H5, 2017, z, COLS).tr.any()
    rows, meta, res = C.tune_cell(f, st, "BBB", H5, 2017, COLS, GRID, 1, NS, True)
    np.testing.assert_array_equal(rows["yhat"].to_numpy(), base_of(f, rows, "bm"))
    assert meta["no_train"] is True and meta["n_estimators"] == 0 and meta["point"] is None and "qlike_val" not in meta and len(res) > 0
    if z == "c":
        assert (base_of(f, rows, "bm") != base_of(f, rows)).all()  # у c — с её сдвигом
    r2, m2, _ = C.own_cell(f, f"T12_26k{z}12", "BBB", H5, 2017, COLS, GRID, 1, store.CELLS)  # общий выбор не читается: опора без деревьев
    np.testing.assert_array_equal(r2["yhat"].to_numpy(), rows["yhat"].to_numpy())
    assert m2["no_train"] is True


def test_load_per_year_skips_no_train_cells(no_early, tmp_path, monkeypatch):
    monkeypatch.setattr(C.data, "TICKERS", TICKERS)
    f = no_early["c"]
    for t in TICKERS:
        rows, meta, _ = C.tune_cell(f, "T26kc12_5", t, H5, 2017, COLS, [GRID[0]], 1, NS, True)
        store.save(rows, meta, "k", tmp_path)
    py = C.load_per_year("T26kc12_5", H5, 2017, [GRID[0]], tmp_path)
    assert sorted(py[2017]["curves"]) == ["AAA", "CCC"] and py[2017]["n_val"] > 0  # BBB — без кривой


def source_cell(f, tmp_path, stage="T12_26kc12", ticker="BBB"):
    rows, meta, _ = C.final_cell(f, stage, ticker, H5, YEAR, COLS, GRID, 1, NS[1], 1, True)
    store.save(rows, meta, "key-src", tmp_path)
    return rows


def u_rows(f, tmp_path, stage, w=None):
    kw = {} if w is None else {"w": w}
    return C.u_cell(f, stage, "BBB", H5, YEAR, None, tmp_path, **kw)


@pytest.mark.parametrize("z", ["q", "c"])
def test_u25_is_bm_plus_quarter_of_trees(world, tmp_path, z):
    f = world.full[(z, H5)]
    src = source_cell(f, tmp_path, f"T12_26k{z}12")
    u, um, _ = u_rows(f, tmp_path, f"T26k{z}u25")
    bm = base_of(f, src, "bm")
    np.testing.assert_allclose(u["yhat"].to_numpy(), bm + 0.25 * (src["yhat"].to_numpy() - bm), rtol=1e-6, atol=1e-9)
    assert um["w"] == 0.25 and um["source_key"] == "key-src" and len(u) == len(src) and um["no_train"] is False


def test_mutant_share_half_is_caught(world, tmp_path):
    f = world.full[("c", H5)]
    src = source_cell(f, tmp_path)
    u, _, _ = u_rows(f, tmp_path, "T26kcu25", 0.5)
    bm = base_of(f, src, "bm")
    assert not np.allclose(u["yhat"].to_numpy(), bm + 0.25 * (src["yhat"].to_numpy() - bm), rtol=1e-6, atol=1e-9)
    assert C.u_cell.__defaults__[-1] == 0.25


def test_u_cell_with_no_train_source_is_opora(no_early, tmp_path):
    f = no_early["c"]
    rows, meta, _ = C.tune_cell(f, "T12_26kc12", "BBB", H5, 2017, COLS, GRID, 1, NS, True)
    store.save(rows, meta, "key-nt", tmp_path)
    u, um, _ = C.u_cell(f, "T26kcu25", "BBB", H5, 2017, None, tmp_path)
    np.testing.assert_array_equal(u["yhat"].to_numpy(), base_of(f, u, "bm"))
    assert um["no_train"] is True


@pytest.mark.parametrize("z", ["q", "c"])
def test_common_trees_find_shift_and_pool_has_no_future_targets(world, z):
    f = shifted(world, z)
    cs = G.setup_all(f, f"T26k{z}v100_5", H5, YEAR, None, TICKERS)
    res = G.tune_group(cs, f"T26k{z}v100_5", H5, YEAR, GRID[1], ["BBB", "CCC"], 1, NS if z == "c" else (150, 300), True)
    for t, (rows, meta, _) in res.items():
        assert np.abs(rows["yhat"].to_numpy() - base_of(f, rows) - SHIFT).max() < 0.1
        assert meta["n_pool_tickers"] == 3 and meta["n_pool_tune"] > meta["n_train_tune"] and meta["n_pool_final"] > meta["n_train_final"]
    jy, jv = pd.Timestamp(year=YEAR, month=1, day=1), pd.Timestamp(year=YEAR - 1, month=1, day=1)
    for c in cs.values():
        assert (c.df.loc[c.fin, f"tp{H5}"] < jy).all() and (c.df.loc[c.tr, f"tp{H5}"] < jv).all()


def test_mutant_target_in_forecast_year_in_pool_is_caught(world, monkeypatch):
    jy = pd.Timestamp(year=YEAR, month=1, day=1)

    def leak(c):
        c.fin = c.fin | (c.m["test"] & c.df["opora"].notna().to_numpy() & np.isfinite(c.rv) & (c.rv > 0))
        return c

    f = world.full[("q", H5)]
    ok = all((c.df.loc[c.fin, f"tp{H5}"] < jy).all() for c in G.setup_all(f, "T26kqv100_5", H5, YEAR, None, TICKERS).values())
    orig = G.setup
    monkeypatch.setattr(G, "setup", lambda *a, **k: leak(orig(*a, **k)))  # пул берёт setup из st29_group
    bad = all((c.df.loc[c.fin, f"tp{H5}"] < jy).all() for c in G.setup_all(f, "T26kqv100_5", H5, YEAR, None, TICKERS).values())
    assert ok and not bad


def test_final_group_common_n_from_source_curves_and_meta(world, tmp_path, monkeypatch):
    monkeypatch.setattr(C.data, "TICKERS", TICKERS)
    f = shifted(world, "c")
    cs = G.setup_all(f, "T12_26kcv100", H5, YEAR, None, TICKERS)
    res = G.tune_group(cs, "T26kcv100_5", H5, YEAR, GRID[1], list(TICKERS), 1, NS, True)
    for y in (2017, YEAR):
        c2 = G.setup_all(f, "T12_26kcv100", H5, y, None, TICKERS)
        for t, (rows, meta, _) in G.tune_group(c2, "T26kcv100_5", H5, y, GRID[1], list(TICKERS), 1, NS, True).items():
            store.save(rows, meta, "k", tmp_path)
    out = G.final_group(cs, "T12_26kcv100", H5, YEAR, [GRID[1]], list(TICKERS), 1, tmp_path, True)
    assert res and all(m["common"] is True and m["anchors"] == [2017, YEAR] and m["n_estimators"] in NS for _, m, _ in out.values())
    for t, (rows, meta, _) in out.items():
        assert np.abs(rows["yhat"].to_numpy() - base_of(f, rows) - SHIFT).max() < 0.1
