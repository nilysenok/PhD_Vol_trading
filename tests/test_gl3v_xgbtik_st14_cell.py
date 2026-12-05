"""xgbtik st14 (круг 6, Т18): границы v0 обучающих строк для строк валидации и прогноза, пол (gp), отбор признаков деревьев (g12 / gp12), ступени, ключ, число задетых строк.

Независимый пересчёт — `T.oracle14` (циклы numpy + МНК + xgboost напрямую). Известный ответ: на панели `spike_panel` (объём BBB со спайками) числа строк вне границ известны
независимо от кода пакета; при отсутствии строк вне границ T18g побитно равна T17o (`st12_cell`); обучение (коэффициенты опоры, деревья, прогноз не задетых строк) от границ не зависит.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, store
from models_v2.gl3v.xgbtik import st12_cell as C12, st14_cell as C, st14_har as R, st14_stages as S, st14_zadeto as Z

CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)
CALM = {"2015-03-11": 40.0, "2015-06-10": 0.001}  # спайки в обучении (2015): границы шире всех v0 валидации и прогноза


def final(var, df, ticker="BBB", h=5, year=2018, n=4, pt=0, cm=C, root=consts.CELLS):
    return cm.final_cell(df, T.STAGE[var][2], ticker, h, year, T12.COLS, H.GRID, pt, n, 1, True, root)


def tune(var, df, ticker="BBB", h=5, year=2018, cm=C, root=consts.CELLS):
    return cm.tune_cell(df, T.STAGE[var][1], ticker, h, year, T12.COLS, H.GRID, 1, H.TEST_NS, root)


def outside(d, lo, hi, a, b):
    """Число строк ряда d (даты от a до b, строки с целью) с v0 вне [lo, hi]."""
    v = d.loc[(d["date"] >= pd.Timestamp(a)) & (d["date"] < pd.Timestamp(b)), "v0"].to_numpy()
    return int(((v < lo) | (v > hi)).sum())


def final_differs(cm, var, df=None, n=4, clip=True, bounds_rows="train", cols=None, root=consts.CELLS, stage_var=None) -> bool:
    """Прогноз, коэффициенты, пол, границы и метрика итоговой ячейки расходятся с независимым пересчётом (или ячейка упала)."""
    df = T.spike_panel() if df is None else df
    cols = T.TREE if cols is None else cols
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.final_cell(df, T.STAGE[stage_var or var][2], "BBB", 5, 2018, T12.COLS, H.GRID, 0, n, 1, True, root)
            pred, _, coef, floor, _, _, bd = T.oracle14(df, "BBB", 5, 2018, cols, H.GRID[0], n, var, clip, bounds_rows)
            pv, dv, _, _, _, _, bdv = T.oracle14(df, "BBB", 5, 2017, cols, H.GRID[0], n, var, clip, bounds_rows)
        va = ((dv["date"] >= T12.jan(2017)) & (dv["date"] < T12.jan(2018)) & (dv["tp5"] < T12.jan(2018))).to_numpy()
        r, yh = dv.loc[va, "y5"].to_numpy(), pv.loc[dv.loc[va, "date"]].to_numpy()
        with np.errstate(all="ignore"):
            q = float(np.mean(r / np.exp(yh) - np.log(r / np.exp(yh)) - 1.0))
        fl = (meta["floor_final"] is None and floor is None) or (meta["floor_final"] is not None and floor is not None and abs(meta["floor_final"] - floor) < 1e-9)
        ok = np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], T12.pick(pred, out["date"]), atol=1e-5)
        return not (ok and fl and np.allclose(meta["har_final"], coef, atol=1e-8) and np.allclose(meta["v0_bounds_final"], bd) and np.allclose(meta["v0_bounds_tune"], bdv)
                    and abs(meta["qlike_val_best"] - q) < 1e-4 * max(1.0, abs(q)))
    except CAUGHT:
        return True


def test_spike_panel_known_values_inside_and_outside_bounds():
    df = T.spike_panel()
    d = T.v0_of(df)
    lo_t, hi_t = d.loc[d["date"] < pd.Timestamp("2017-01-01"), "v0"].agg(["min", "max"])
    lo_f, hi_f = d.loc[d["date"] < pd.Timestamp("2018-01-01"), "v0"].agg(["min", "max"])
    v = lambda day: float(d.loc[d["date"] == pd.Timestamp(day), "v0"].iloc[0])  # noqa: E731
    assert v("2017-03-15") > hi_t and v("2017-06-14") < lo_t  # спайки валидации — вне границ настройки
    assert hi_t < v("2018-03-14") < hi_f  # прогнозный день внутри границ итоговой модели, но вне границ настройки
    assert v("2018-06-13") > hi_f and v("2018-09-12") < lo_f  # вне границ итоговой


@pytest.mark.parametrize("var", ["g", "gp"])
def test_final_cell_matches_independent_oracle_and_counts_rows_outside(var):
    df = T.spike_panel()
    assert not final_differs(C, var, df)
    _, meta, _ = final(var, df)
    d = T.v0_of(df)
    lo_t, hi_t = d.loc[d["date"] < pd.Timestamp("2017-01-01"), "v0"].agg(["min", "max"])
    lo_f, hi_f = d.loc[d["date"] < pd.Timestamp("2018-01-01"), "v0"].agg(["min", "max"])
    assert meta["n_clip_test"] == outside(d, lo_f, hi_f, "2018-01-01", "2018-12-25") == 2  # D (v0 выше max) и E (ниже min) — известный ответ
    assert meta["n_clip_val"] == outside(d, lo_t, hi_t, "2017-01-01", "2017-12-25") > 2  # спайки и последующие дни с заниженным средним
    assert final_differs(C, var, df, clip=False)  # пересчёт без границ — иной ответ: тест не пуст


def test_final_cell_on_dirty_panel_agrees_with_oracle():  # rv ≤ 0, пропуски, объём ≤ 0 — как в реальной матрице
    assert not final_differs(C, "g", T.spike_panel(post=T12.dirty))


@pytest.mark.parametrize("var", ["g", "gp"])
def test_tune_cell_agrees_with_oracle_and_clips_validation_rows_by_tune_bounds(var):
    df = T.spike_panel()
    out, meta, res = tune(var, df)
    with np.errstate(all="ignore"):
        pred, d, coef, floor, _, base, bd = T.oracle14(df, "BBB", 5, 2018, T.TREE, H.GRID[meta["point"]], meta["n_estimators"], var)
        _, _, coef_t, _, _, _, bd_t = T.oracle14(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, var)
    assert np.allclose(meta["har_tune"], coef_t, atol=1e-8) and np.allclose(meta["har_final"], coef, atol=1e-8)
    assert np.allclose(meta["v0_bounds_tune"], bd_t) and np.allclose(meta["v0_bounds_final"], bd)
    np.testing.assert_allclose(out["yhat"], T12.pick(pred, out["date"]), atol=1e-5)
    assert meta["n_clip_val"] > 2 and meta["n_clip_test"] == 2 and np.isfinite(meta["qlike_val"]).all()


def test_zero_cell_is_support_with_bounds_of_final_model_on_forecast_rows():
    df = T.spike_panel()
    out, meta, _ = C.zero_cell(df, "T18g_0", "BBB", 5, 2018, T12.COLS)
    _, d, _, _, _, base, _ = T.oracle14(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 2, "g")
    np.testing.assert_allclose(out["yhat"], T12.pick(pd.Series(base, index=d["date"]), out["date"]), atol=1e-9)
    assert meta["n_estimators"] == 0 and meta["n_clip_test"] == 2


def test_equals_T17o_bitwise_when_no_rows_outside_and_training_unchanged_when_there_are():
    calm = T.spike_panel(spikes=CALM)
    for fn, args in ((C.final_cell, (0, 4)), ):  # итоговая ячейка
        a = fn(calm, "T12_18g", "BBB", 5, 2018, T12.COLS, H.GRID, *args, 1, True)
        b = C12.final_cell(calm, "T12_17o", "BBB", 5, 2018, T12.COLS, H.GRID, *args, 1, True)
        assert a[1]["n_clip_val"] == a[1]["n_clip_test"] == 0
        assert np.array_equal(a[0]["yhat"], b[0]["yhat"]) and a[1]["s2_tr"] == b[1]["s2_tr"] and a[1]["s2_val"] == b[1]["s2_val"] and a[1]["qlike_val_best"] == b[1]["qlike_val_best"]
        assert np.array_equal(a[2], b[2]) if isinstance(a[2], np.ndarray) else a[2].equals(b[2])
    ta, tb = tune("g", calm), C12.tune_cell(calm, "T17o_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS)
    assert np.array_equal(ta[0]["yhat"], tb[0]["yhat"]) and ta[1]["qlike_val"] == tb[1]["qlike_val"] and (ta[1]["point"], ta[1]["n_estimators"]) == (tb[1]["point"], tb[1]["n_estimators"])
    za, zb = C.zero_cell(calm, "T18g_0", "BBB", 5, 2018, T12.COLS), C12.zero_cell(calm, "T17o_0", "BBB", 5, 2018, T12.COLS)
    assert np.array_equal(za[0]["yhat"], zb[0]["yhat"])
    spiky = T.spike_panel()  # границы задевают строки: обучение прежнее, прогноз не задетых строк прежний, задетых — иной
    a, b = final("g", spiky), C12.final_cell(spiky, "T12_17o", "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True)
    assert a[1]["har_final"] == b[1]["har_final"] and a[1]["har_tune"] == b[1]["har_tune"] and a[1]["s2_tr"] == b[1]["s2_tr"]  # обучение не меняется
    d = T.v0_of(spiky)
    hit = a[0]["date"].isin(d.loc[(d["v0"] > a[1]["v0_bounds_final"][1]) | (d["v0"] < a[1]["v0_bounds_final"][0]), "date"]).to_numpy()
    assert hit.sum() == 2 and np.array_equal(a[0]["yhat"][~hit], b[0]["yhat"][~hit]) and not np.allclose(a[0]["yhat"][hit], b[0]["yhat"][hit])


def test_floor_gp_from_training_rows_and_same_bounds_as_g():
    df = T.spike_panel()
    _, mg, _ = final("g", df)
    _, mp, _ = final("gp", df)
    pred, d, coef, floor, _, _, _ = T.oracle14(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, "gp")
    assert mg["floor_final"] is None and mp["floor_final"] == pytest.approx(floor, rel=1e-12) and floor > 0 and mp["v0_bounds_final"] == mg["v0_bounds_final"]
    assert mp["har_final"] != mg["har_final"]  # пол меняет опору


def test_selected_columns_by_anchor_previous_year_and_first_anchor_all(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017], {**T.GAIN})
    T.write_gains(cells, 5, [2018], {**{k: 0.0 for k in T.GAIN}, "rv_d": 100.0, "rv_m": 90.0, "rv_2w": 80.0})  # якорь 2018 не должен видеть total_gain модели якоря 2018
    own = [c for c in T12.COLS if c in consts.OWN_NAMES]
    top = [c for c in own if c in ("jump", "rv", "rv_w")]  # три лучших у якоря Y−1 = 2017, порядок — как в cols
    assert S.cols_for("T18g12_5", 5, 2018, T12.COLS, cells) == top + ["w0", "m0"]
    assert S.cols_for("T18gp12_5", 5, 2018, T12.COLS, cells) == top + ["w0", "m0"] and S.cols_for("T12_18g12", 5, 2018, T12.COLS, cells) == top + ["w0", "m0"]
    assert S.cols_for("T18g12_5", 5, 2017, T12.COLS, cells) == own + ["w0", "m0"]  # якорь 2017 — все 23 (здесь 7)
    assert S.cols_for("T18g_5", 5, 2018, T12.COLS, cells) == own + ["w0", "m0"] and S.cols_for("T18gp_0", 5, 2018, T12.COLS, cells) == own + ["w0", "m0"]


def test_g12_cells_use_selected_columns_and_agree_with_oracle(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    df, sel = T.spike_panel(), ["rv_w", "jump", "rv", "w0", "m0"]
    for var, stage_var in (("g", "g12"), ("gp", "gp12")):
        assert not final_differs(C, var, df, cols=sel, root=cells, stage_var=stage_var)
        out, meta, _ = C.final_cell(df, T.STAGE[stage_var][2], "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
        assert meta["cols"] == sel and meta["n_features"] == 5
        t = C.tune_cell(df, T.STAGE[stage_var][1], "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, cells)
        assert t[1]["cols"] == sel
        full = C.final_cell(df, T.STAGE[var][2], "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
        assert not np.allclose(full[0]["yhat"], out["yhat"])  # другие входы деревьев — другой прогноз
    z = C.final_cell(df, "T12_18g12", "BBB", 5, 2017, T12.COLS, H.GRID, 0, 4, 1, True, cells)  # якорь 2017 — gains не нужны (все признаки)
    assert z[1]["cols"] == [c for c in T12.COLS if c in consts.OWN_NAMES] + ["w0", "m0"]


def test_multi_stage_picks_common_point_from_its_own_source_curves(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    for y, q in ((2017, K.const_q(1.0, 5.0)), (2018, K.const_q(3.0, 2.0))):  # среднее по годам: точка 0 — 2,0; точка 1 — 3,5 (по одному 2018 году выбрана была бы точка 1)
        K.write_source(cells, "T18g12_5", 5, y, q)
        K.write_source(cells, "T18g_5", 5, y, K.const_q(5.0, 1.0))
    _, meta, _ = C.run_stage_cell(T.spike_panel(), "T12_18g12", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, "T18g12_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    _, m2, _ = C.run_stage_cell(T.spike_panel(), "T12_18g", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)
    assert m2["source"] == "T18g_5" and m2["point"] == 1


def test_stages_registry_chains_inputs_and_key(registered, tmp_path):
    assert set(S.ST14) == {"T18g_0", "T18g_5", "T12_18g", "T18gp_0", "T18gp_5", "T12_18gp", "T18g12_5", "T12_18g12", "T18gp12_5", "T12_18gp12"}
    assert S.CHAINS == {"g": ("T18g_0", "T18g_5", "T12_18g"), "gp": ("T18gp_0", "T18gp_5", "T12_18gp"), "g12": ("T18g12_5", "T12_18g12"), "gp12": ("T18gp12_5", "T12_18gp12")}
    assert [otchet_vybor.n_inputs(s) for s in ("T18g_5", "T12_18gp", "T18g12_5", "T12_18gp12")] == [25, 25, 14, 14]
    assert all(s in consts.STAGES and not consts.STAGES[s][1] for s in S.ST14)
    cells = tmp_path / "cells"
    ctx = {"matrix": "m", "code": "c", "cols": T12.COLS, "grid": "g"}
    assert S.key(ctx, "T12_18g", "BBB", 5, 2018, cells) is None and S.key(ctx, "T18g12_5", "BBB", 5, 2018, cells) is None  # источник / total_gain не готовы
    k0 = S.key(ctx, "T18g_5", "BBB", 5, 2018, cells)
    assert k0 and k0 != S.key(ctx, "T18gp_5", "BBB", 5, 2018, cells) != S.key(ctx, "T18g_0", "BBB", 5, 2018, cells)
    T.write_gains(cells, 5, [2017])
    k12 = S.key(ctx, "T18g12_5", "BBB", 5, 2018, cells)
    T.write_gains(cells, 5, [2017], {**T.GAIN, "rv_d": 50.0})  # total_gain другой — другой ключ (и другие входы)
    assert k12 and S.key(ctx, "T18g12_5", "BBB", 5, 2018, cells) != k12
    assert S.key(ctx, "T18g12_5", "BBB", 5, 2017, cells) and S.code_sha() == S.code_sha()


def test_zadeto_collects_row_counts_by_year_and_refuses_incomplete(tmp_path):
    root = tmp_path / "cells"
    for y in consts.ANCHORS:
        for h in consts.HORIZONS:
            for t in data.TICKERS:
                pq, js = store.paths("T18g_0", t, h, y, root)
                pq.parent.mkdir(parents=True, exist_ok=True)
                js.write_text(json.dumps({"n_test": 10, "n_clip_test": 3 if y == 2025 else 0, "n_val": 7, "n_clip_val": 1}))
    rows = Z.collect("T18g_0", root)
    by = dict((r[0], r[1:]) for r in Z.by_year(rows))
    n = len(data.TICKERS) * len(consts.HORIZONS)
    assert by[2025] == (10 * n, 3 * n, 7 * n, n) and by[2017] == (10 * n, 0, 7 * n, n) and len(rows) == 27
    store.paths("T18g_0", "SBER", 5, 2020, root)[1].unlink()
    with pytest.raises(FileNotFoundError):
        Z.collect("T18g_0", root)
