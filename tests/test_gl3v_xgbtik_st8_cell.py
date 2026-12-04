"""xgbtik st8 (круг 2, Т14): таблица ступеней, опора со скачком, окно опоры, усадка, наборы входов, общий выбор — независимый пересчёт (numpy + xgboost).

Каждая ячейка (итог и настройка) сверяется с `T.oracle`: коэффициенты МНК, fb, α, окно W, обучение деревьев на расширяющемся окне — без кода пакета.
Известный ответ: без шума и дрейфа ячейка со скачком точна; реальная ячейка SBER h5 2017: α = 1 и W больше истории воспроизводят T13_a побитно.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st8_helpers as T

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import cell, consts, grid, otchet_vybor, st7_cell, st7_har, store
from models_v2.gl3v.xgbtik import st8_cell as C, st8_har as R, st8_stages as S

KW = {"T14j": {"jump": True}, "T14o2": {"W": 2}, "T14o3": {"W": 3}, "T14o4": {"W": 4}, "T14u50": {"alpha": 0.5}, "T14u75": {"alpha": 0.75},
      "T14p4": {}, "T14p122": {}}
COLS_OF = {"T14p4": T.OWN4, "T14p122": T.COLS}  # входы деревьев; остальные — все собственные (T.OWN7)
ORDER = ("T14u75", "T6_14u75", "T14u50", "T6_14u50", "T14o3", "T6_14o3", "T14j", "T6_14j", "T14p4", "T6_14p4", "T14o2", "T6_14o2", "T14o4", "T6_14o4",
         "T14p122", "T6_14p122")


def all_cols() -> list:
    mk = [f"rv_{ix}_{k}" for ix in ("MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG") for k in range(9)]
    return list(consts.OWN_NAMES) + mk + [f"ext_{i}" for i in range(234 - 23 - len(mk))]


def test_stage_table_order_sources_and_inputs():
    assert S.ORDER == ORDER and len(S.ST8) == 16
    for v, kw in KW.items():
        for name, kind, src in ((v, "tune", None), ("T6_" + v[1:], "common", v)):
            sp = S.ST8[name]
            assert (sp["kind"], sp["source"]) == (kind, src), name
            assert (sp["jump"], sp["W"], sp["alpha"]) == (kw.get("jump", False), kw.get("W"), kw.get("alpha")), name
    ac = all_cols()
    assert len(ac) == 234 and [len(S.cols_of(s, ac)) for s in ("T14j", "T14u50", "T14p4", "T14p122", "T6_14p122")] == [23, 23, 4, 122, 122]
    assert S.cols_of("T14p4", ac) == ["rv_d", "rv_w", "rv_m", "jump"] and S.cols_of("T6_14p4", ac) == S.cols_of("T14p4", ac)
    assert S.cols_of("T14p122", ac)[:23] == S.cols_of("T14j", ac) and S.cols_of("T14o3", ac) == S.cols_of("T14j", ac)
    with pytest.raises(ValueError):
        S.cols_of("T14p4", [c for c in ac if c != "jump"])


def test_register_adds_names_and_input_counts():
    S.register()
    assert all(s in consts.STAGES and consts.STAGES[s][1] is False for s in ORDER)
    assert [otchet_vybor.n_inputs(s) for s in ("T14j", "T6_14p4", "T14p122")] == [23, 4, 122]


def test_jshare_known_values_same_row_and_finite():
    d = pd.DataFrame({"rv_d": [2.0, 4.0, 0.0, -1.0, np.nan, 4.0, 1e-320, 5.0], "jump": [1.0, 8.0, 1.0, 1.0, 1.0, np.nan, 1e300, np.inf]})
    np.testing.assert_array_equal(R.jshare(d), [0.5, 2.0, 0, 0, 0, 0, 0, 0])


def test_without_j_equals_st7_har_bitwise_and_j_adds_column():
    d = T.spanel(noise=0.3)
    d = d[d["ticker"] == "AAA"].reset_index(drop=True)
    y, mask = np.log(d["y5"].fillna(1.0).to_numpy()), (d["y5"].notna() & (d["tp5"] < T.jan(2018))).to_numpy()
    np.testing.assert_array_equal(R.fit(d, y, mask, False), st7_har.fit(d, y, mask))
    np.testing.assert_array_equal(R.predict(d, R.fit(d, y, mask, False), 1.5, False), st7_har.predict(d, st7_har.fit(d, y, mask), 1.5))
    cj = R.fit(d, y, mask, True)
    assert len(cj) == 5 and R.design(d, True).shape[1] == 5 and R.predict(d, cj, 0.0, True).shape == (len(d),)
    assert R.fit(d.iloc[:5], y[:5], mask[:5], True) is None


@pytest.mark.parametrize("v", list(KW))
def test_final_cell_matches_independent_oracle(v):
    df, kw = T.spanel(), KW[v]
    out, meta, _ = T.final(C, "T6_" + v[1:], df)
    pred, d, coef, fb = T.oracle(df, "BBB", 5, 2018, COLS_OF.get(v, T.OWN7), H.GRID[0], 4, **kw)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["fallback_final"] == pytest.approx(fb) and (meta["jump"], meta["W"], meta["alpha"]) == (kw.get("jump", False), kw.get("W"), kw.get("alpha"))
    assert meta["n_train_final"] == int((d["tp5"] < T.jan(2018)).sum()) and set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all()


@pytest.mark.parametrize("v", list(KW))
def test_tune_cell_matches_independent_oracle_and_residuals(v):
    df, kw = T.spanel(), KW[v]
    out, meta, res = T.tune(C, v, df)
    cols = COLS_OF.get(v, T.OWN7)
    pred, d, coef, fb = T.oracle(df, "BBB", 5, 2017, cols, H.GRID[meta["point"]], meta["n_estimators"], **kw)  # модель настройки: граница — год Y−1
    np.testing.assert_allclose(meta["har_tune"], coef, atol=1e-8)
    np.testing.assert_allclose(res["yhat"], T.pick(pred, res["date"]), atol=1e-5)
    assert res["date"].dt.year.eq(2017).all() and len(res) == meta["n_val"]
    q0 = cell._qlike(res["rv"].to_numpy(), res["yhat"].to_numpy())
    assert q0 == pytest.approx(meta["qlike_val_best"], rel=1e-9) and len(meta["qlike_val"]) == len(H.GRID) * len(H.TEST_NS)
    assert np.var((res["y"] - res["yhat"])[res["rv"] > 0], ddof=1) == pytest.approx(meta["s2_val"], rel=1e-9)
    pf, *_ = T.oracle(df, "BBB", 5, 2018, cols, H.GRID[meta["point"]], meta["n_estimators"], **kw)
    np.testing.assert_allclose(out["yhat"], T.pick(pf, out["date"]), atol=1e-5)


def test_jump_regressor_known_answer_noise_free():
    df = T.spanel(noise=0.0, drift=0.0)
    for tick in T.TICKERS:
        out, meta, _ = T.final(C, "T6_14j", df, tick)
        np.testing.assert_allclose(meta["har_final"], T.COEF[tick], atol=1e-8)
        np.testing.assert_allclose(out["yhat"], out["y"], atol=1e-4)
    plain = st7_cell.final_cell(df, "T6_13_a", "BBB", 5, 2018, T.COLS, H.GRID, 0, 4, 1, True)[0]  # без j опора неточна
    assert np.abs(plain["yhat"] - plain["y"]).max() > 0.1


def test_window_rows_trees_expanding_and_big_window_equals_base():
    df = T.spanel()
    d = df[(df["ticker"] == "BBB") & df["y5"].notna()]
    for v, W in (("T14o2", 2), ("T14o3", 3), ("T14o4", 4)):
        _, mf, _ = T.final(C, "T6_" + v[1:], df)
        _, mt, _ = T.tune(C, v, df)
        assert mf["n_fit_final"] == int(((d["tp5"] < T.jan(2018)) & (d["date"] >= T.jan(2018 - W))).sum())
        assert (mf["n_fit_final"] < mf["n_train_final"]) == (W < 4)  # история с 06.2014: окно 4 лет на якоре 2018 — вся история
        assert mt["n_fit_tune"] == int(((d["tp5"] < T.jan(2017)) & (d["date"] >= T.jan(2017 - W))).sum())
        assert mf["n_train_final"] == int((d["tp5"] < T.jan(2018)).sum())  # деревья — расширяющееся окно
    S.ST8["T6_14base"] = {**S.BASE, "kind": "common", "source": None}
    S.ST8["T6_14w50"] = {**S.BASE, "W": 50, "kind": "common", "source": None}
    S.ST8["T6_14a1"] = {**S.BASE, "alpha": 1.0, "kind": "common", "source": None}
    try:
        b = T.final(C, "T6_14base", df)
        for name in ("T6_14w50", "T6_14a1"):
            w = T.final(C, name, df)
            np.testing.assert_array_equal(w[0]["yhat"].to_numpy(), b[0]["yhat"].to_numpy())
            np.testing.assert_array_equal(w[1]["har_final"], b[1]["har_final"])
        st7 = st7_cell.final_cell(df, "T6_13_a", "BBB", 5, 2018, T.COLS, H.GRID, 0, 4, 1, True)
        np.testing.assert_array_equal(b[0]["yhat"].to_numpy(), st7[0]["yhat"].to_numpy())  # опора Т13 = Т14 без вариантов, побитно
    finally:
        for name in ("T6_14base", "T6_14w50", "T6_14a1"):
            S.ST8.pop(name)


def test_dirty_rows_stay_out_of_regression_and_j_is_zero():
    def dirty(d):
        d.loc[d.index[::7], "rv_d"] = 0.0
        d.loc[d.index[3::11], "rv_w"] = np.nan
        d.loc[d.index[2::17], "rv_m"] = -1.0
        d.loc[d.index[1::9], "jump"] = np.nan  # пригодная по HAR строка с пропуском jump: j = 0
        return d
    df = T.spanel(post=dirty)
    with np.errstate(all="ignore"):
        out, meta, res = T.final(C, "T6_14j", df)
        pred, d, coef, fb = T.oracle(df, "BBB", 5, 2018, T.OWN7, H.GRID[0], 4, jump=True)
    assert np.isfinite(out["yhat"]).all() and np.isfinite(res["yhat"]).all() and np.isfinite(meta["har_final"]).all()
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)


def write_source(root, stage, h, year, q):
    """Ячейки источника (17 бумаг): у точки 0 потеря q[0], у точки 1 — q[1]; json + пустой parquet."""
    for t in data.TICKERS:
        pq, js = store.paths(stage, t, h, year, root)
        pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        pt = 0 if q[0] <= q[1] else 1
        js.write_text(json.dumps({"stage": stage, "ticker": t, "h": h, "year": year, "point": pt, "params": H.GRID[pt], "n_val": 100,
                                  "key": f"{stage}{year}", "qlike_val": [[0, 2, q[0]], [0, 4, q[0]], [1, 2, q[1]], [1, 4, q[1]]]}))


def test_common_stage_reads_curves_of_its_own_source(tmp_path):
    for s, q in (("T14u75", (2.0, 1.0)), ("T14u50", (1.0, 2.0)), ("T13_a", (1.0, 2.0)), ("T14o2", (1.0, 2.0))):
        write_source(tmp_path, s, 5, 2018, q)
    out, meta, res = C.run_stage_cell(T.spanel(), "T6_14u75", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert (meta["point"], meta["n_estimators"], meta["source"], meta["common"]) == (1, 2, "T14u75", True) and "qlike_val_mean17" in meta
    out2, meta2, _ = C.run_stage_cell(T.spanel(), "T6_14u50", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta2["point"] == 0 and meta2["source"] == "T14u50"
    assert all(S.ST8["T6_14" + v[3:]]["source"] == v for v in KW)


def test_key_depends_on_variant_source_grid_and_code(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": all_cols()}
    k = lambda c, s: S.key(c, s, "SBER", 5, 2018, tmp_path)  # noqa: E731
    keys = {s: k(ctx, s) for s in S.ST8 if S.ST8[s]["kind"] == "tune"}
    assert len(set(keys.values())) == 8 and k({**ctx, "code": "c2"}, "T14j") != keys["T14j"] and k({**ctx, "grid": "x"}, "T14j") != keys["T14j"]
    assert k(ctx, "T6_14u75") is None  # источник не готов
    for s in ("T14u75", "T14u50"):
        write_source(tmp_path, s, 5, 2018, (1.0, 2.0))
    k1, k2 = k(ctx, "T6_14u75"), k(ctx, "T6_14u50")
    assert k1 and k2 and k1 != k2 and k(ctx, "T6_14o3") is None
    js =store.paths("T14u75", data.TICKERS[0], 5, 2018, tmp_path)[1]
    js.write_text(json.dumps({**json.loads(js.read_text()), "key": "другой"}))
    assert k(ctx, "T6_14u75") != k1
    assert set(S.CODE_FILES) >= {"st8_stages.py", "st8_cell.py", "st8_har.py", "st7_har.py"} and S.code_sha() != store.code_sha()


REAL = ("SBER", 5, 2017)


def have() -> bool:
    return consts.MATRIX.exists() and store.paths("T13_a", *REAL)[1].exists()


@pytest.mark.skipif(not have(), reason="нет матрицы или ячейки T13_a")
@pytest.mark.parametrize("name,patch", [("T14_a1", {"alpha": 1.0}), ("T14_w50", {"W": 50})])
def test_real_cell_alpha_one_and_huge_window_reproduce_t13_a_bitwise(name, patch, monkeypatch):
    monkeypatch.setitem(S.ST8, name, {**S.BASE, **patch, "kind": "tune", "source": None})
    panel, cols = pd.read_parquet(consts.MATRIX), data.feature_cols()
    out, meta, _ = C.run_stage_cell(panel, name, *REAL[:1], REAL[1], REAL[2], cols, grid.read_setka(consts.SETKA))
    src, sm = pd.read_parquet(store.paths("T13_a", *REAL)[0]), json.loads(store.paths("T13_a", *REAL)[1].read_text())
    assert np.array_equal(src["yhat"].to_numpy(), out["yhat"].to_numpy()) and np.array_equal(src["date"].to_numpy(), out["date"].to_numpy())
    assert (meta["point"], meta["n_estimators"]) == (sm["point"], sm["n_estimators"]) and meta["qlike_val"] == sm["qlike_val"]
    assert meta["s2_tr"] == sm["s2_tr"] and meta["s2_val"] == sm["s2_val"] and meta["har_final"] == sm["har_final"] and out["date"].max() <= pd.Timestamp("2017-12-31")


@pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет матрицы")
def test_real_columns_and_jump_share():
    cols = data.feature_cols()
    assert [len(S.cols_of(s, cols)) for s in ("T14j", "T14p4", "T14p122")] == [23, 4, 122]
    d = pd.read_parquet(consts.MATRIX, columns=["rv_d", "jump"])
    j = R.jshare(d)
    assert np.isfinite(j).all() and (j >= 0).all() and (j[~(d["rv_d"] > 0).to_numpy()] == 0).all()
