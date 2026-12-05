"""xgbtik st12 (круг 5, Т17): компоненты d1 / d2 / v0, опора трёх вариантов (l — короткие лаги, p — пол 1-го процентиля, o — объём), ступени, ключ.

Независимый пересчёт (циклы numpy + МНК + xgboost напрямую). Известный ответ: без шума и дрейфа ячейка T17x_0 восстанавливает цель (коэффициенты опоры = коэффициенты цели; у p цель
построена по ограниченным регрессорам с известным полом). Пол: значение известно (rv = 1…100 → 1,99), считается только по обучающим строкам, применяется к строкам валидации и
прогноза снизу, не меняет исходную цель (деревья, потеря, остатки); у l и o пола нет. Грязные строки (rv ≤ 0, пропуск, объём ≤ 0 / пропуск) не ломают регрессию.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_helpers as T
from test_gl3v_xgbtik_st12_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import cell, consts, otchet_vybor, store
from models_v2.gl3v.xgbtik import st12_cell as C, st12_har as R, st12_stages as S

VARS = T.VARS


def final(var, df, ticker="BBB", h=5, year=2018, n=4, pt=0):
    return C.final_cell(df, T.STAGE[var][2], ticker, h, year, T.COLS, H.GRID, pt, n, 1, True)


def tune(var, df, ticker="BBB", h=5, year=2018):
    return C.tune_cell(df, T.STAGE[var][1], ticker, h, year, T.COLS, H.GRID, 1, H.TEST_NS)


def test_components_known_values_d1_d2_v0_guards_and_tickers_interleaved():
    n = 80
    rv = np.linspace(1.0, 9.0, n) ** 2
    vol = np.exp(np.sin(np.arange(n)))
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "ticker": "A", "rv": rv, "rsv_neg": rv * 0.25, "volume": vol})
    c = R.components(d)
    np.testing.assert_array_equal(c["d1"].to_numpy()[1:], rv[:-1])  # RV дня t−1; в первой строке пропуск
    np.testing.assert_array_equal(c["d2"].to_numpy()[2:], rv[:-2])
    assert np.isnan(c["d1"].iloc[0]) and np.isnan(c["d2"].iloc[:2]).all()
    ref = [np.log(vol[i]) - np.log(vol[max(0, i - 21):i + 1].mean()) for i in range(n)]  # окно t−21…t: 22 дня, день t включён, ранние — по имеющимся
    np.testing.assert_allclose(c["v0"], ref, atol=1e-12)
    assert c["v0"].iloc[0] == 0.0 and c["v0"].iloc[22] != pytest.approx(np.log(vol[22]) - np.log(vol[0:23].mean()))  # день t−22 из окна выпал
    np.testing.assert_allclose(c["sn0"], 0.25, atol=1e-12)
    b = d.assign(ticker="B", rv=[10 * x + 1 for x in rv], volume=vol[::-1] + 0.5)
    mixed = pd.concat([d, b]).sort_values(["date", "ticker"]).reset_index(drop=True)
    cm = R.components(mixed)
    for t, ref_df in (("A", R.components(d)), ("B", R.components(b))):
        np.testing.assert_array_equal(cm[mixed["ticker"] == t].to_numpy(), ref_df.to_numpy())  # лаги и среднее объёма — по своей бумаге


def test_v0_guards_zero_negative_missing_volume_and_nonpositive_mean():
    vol = [2.0, 0.0, -3.0, np.nan, 4.0, 1e-320, 5.0]
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=7), "ticker": "A", "rv": 1.0, "rsv_neg": 0.5, "volume": vol})
    v0 = R.components(d)["v0"].to_numpy()
    assert np.isfinite(v0).all() and v0[0] == 0.0 and (v0[1:4] == 0.0).all()  # volume ≤ 0 / пропуск — 0
    mean_bad = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=2), "ticker": "A", "rv": 1.0, "rsv_neg": 0.5, "volume": [-5.0, 1.0]})
    assert R.components(mean_bad)["v0"].iloc[1] == 0.0  # среднее окна (−2) ≤ 0
    ref = T.comps12(d["rv"].to_numpy().repeat(1) * np.ones(7), d["rsv_neg"].to_numpy() * np.ones(7), vol)["v0"]
    np.testing.assert_allclose(v0, ref, atol=1e-12)


def test_components_use_only_past_and_current_day():
    df = T.spanel(tickers=("AAA",))
    base = R.components(df)
    k = 700
    df2 = df.copy()
    df2.loc[k + 1:, ["rv", "rsv_neg", "volume"]] = df2.loc[k + 1:, ["rv", "rsv_neg", "volume"]] * 7.0
    new = R.components(df2)
    cols = ["d0", "w0", "m0", "sn0", "d1", "d2", "v0"]
    np.testing.assert_array_equal(base.iloc[:k + 1][cols].to_numpy(), new.iloc[:k + 1][cols].to_numpy())
    assert not np.array_equal(base.iloc[k + 1:][cols].to_numpy(), new.iloc[k + 1:][cols].to_numpy())


def test_components_match_independent_loops_on_synthetic_panel():
    df = T.spanel(post=T.dirty)
    c = R.components(df)
    for t in T.TICKERS:
        ix = df.index[df["ticker"] == t]
        sub = df.loc[ix].sort_values("date")
        ref = T.comps12(sub["rv"], sub["rsv_neg"], sub["volume"])
        got = c.loc[sub.index]
        for k, v in ref.items():
            np.testing.assert_allclose(got[k].to_numpy(), v, atol=1e-12, equal_nan=True, err_msg=k)
    with pytest.raises(ValueError):
        R.components(pd.concat([df, df]))  # индекс не уникален


def test_stage_table_order_sources_and_inputs():
    assert S.ORDER == tuple(s for v in VARS for s in T.STAGE[v]) and S.CHAINS == {v: T.STAGE[v] for v in VARS}
    for v in VARS:
        zero, tuned, multi = T.STAGE[v]
        assert [(S.ST12[s]["kind"], S.ST12[s]["var"], S.ST12[s]["source"]) for s in (zero, tuned, multi)] == [("zero", v, None), ("tune", v, None), ("multi", v, tuned)]
    ac = K.all_cols()
    own = consts.stage_cols("T3a", ac)
    assert len(ac) == 234 and len(own) == 23 and S.cols_of(ac) == own + ["w0", "m0"] and len(S.cols_of(ac)) == S.N_INPUTS == 25
    with pytest.raises(ValueError):
        S.cols_of(ac + ["w0"])


def test_register_adds_names_and_input_counts(registered):
    assert all(s in consts.STAGES and consts.STAGES[s][1] is False for s in S.ORDER)
    assert [otchet_vybor.n_inputs(s) for s in S.ORDER] == [25] * 9


def test_floor_value_known_and_only_for_variant_p():
    d = pd.DataFrame({"d0": np.arange(1.0, 101.0)})
    assert R.floor_of(d, "p") == pytest.approx(1.99) and R.floor_of(d, "l") is None and R.floor_of(d, "o") is None
    d.loc[5, "d0"] = np.nan
    assert R.floor_of(d, "p") == pytest.approx(np.percentile(np.delete(np.arange(1.0, 101.0), 5), 1.0))  # пропуск в процентиль не входит


@pytest.mark.parametrize("var", ("l", "o"))
def test_zero_cell_recovers_exact_target_without_noise(var):
    df = T.spanel(var, noise=0.0, drift=0.0)
    out, meta, res = C.run_stage_cell(df, T.STAGE[var][0], "BBB", 5, 2018, T.COLS, H.GRID)
    np.testing.assert_allclose(out["yhat"], np.log(out["rv"] + consts.EPS), atol=1e-6)
    a, b, c, d = T.COEF["BBB"]
    np.testing.assert_allclose(meta["har_final"], (a, b, c, d, T.E_SN) + ((T.F1, T.F2) if var == "l" else (T.G_V,)), atol=1e-6)
    assert meta["n_estimators"] == 0 and meta["point"] is None and meta["var"] == var and meta["floor_final"] is None and len(res) == meta["n_val"]


def test_zero_cell_p_recovers_target_built_on_floored_regressors():
    base = T.spanel("p", noise=0.0, drift=0.0)
    f = T.floor_rule(T.comps12(*(base[base["ticker"] == "BBB"].sort_values("date")[c] for c in ("rv", "rsv_neg", "volume")))["d0"][
        (base[base["ticker"] == "BBB"].sort_values("date")["tp5"] < T.jan(2018)).to_numpy()])
    df = T.spanel("p", noise=0.0, drift=0.0, floor=f)
    d = df[(df["ticker"] == "BBB") & df["y5"].notna() & (df["tp5"] < T.jan(2018))]
    assert np.log(d["y5"]).min() > np.log(f) + 0.05  # цель не ниже пола: пол цели оценки в этом тесте не действует
    out, meta, _ = C.run_stage_cell(df, "T17p_0", "BBB", 5, 2018, T.COLS, H.GRID)
    assert meta["floor_final"] == pytest.approx(f)
    np.testing.assert_allclose(meta["har_final"], (*T.COEF["BBB"], T.E_SN), atol=1e-6)
    np.testing.assert_allclose(out["yhat"], np.log(out["rv"] + consts.EPS), atol=1e-6)
    raw = C.zero_cell(T.spanel("p", noise=0.0, drift=0.0), "T17p_0", "BBB", 5, 2018, T.COLS)[1]  # на цели без пола пол всё равно один и тот же, коэффициенты — другие
    assert raw["floor_final"] == pytest.approx(f) and not np.allclose(raw["har_final"], meta["har_final"], atol=1e-3)


@pytest.mark.parametrize("var", VARS)
def test_zero_cell_equals_oracle_base(var):
    df = T.spanel(var)
    out, meta, _ = C.run_stage_cell(df, T.STAGE[var][0], "BBB", 5, 2018, T.COLS, H.GRID)
    _, d, coef, floor, _, base = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 2, var)
    te = ((d["date"] >= T.jan(2018)) & (d["date"] < T.jan(2019))).to_numpy()
    np.testing.assert_allclose(out["yhat"], base[te], atol=1e-9)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["floor_final"] == (pytest.approx(floor) if floor is not None else None)


@pytest.mark.parametrize("var", VARS)
def test_final_cell_matches_independent_oracle(var):
    df = T.spanel(var)
    out, meta, res = final(var, df)
    pred, d, coef, floor, fb, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, var)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["fallback_final"] == pytest.approx(fb) and meta["var"] == var and meta["n_features"] == 9
    assert meta["floor_final"] == (pytest.approx(floor) if floor is not None else None)
    assert meta["n_train_final"] == int((d["tp5"] < T.jan(2018)).sum()) and set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all()
    pv, _, cv, flv, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, var)  # остатки валидации — модель без года Y−1
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)
    assert meta["floor_tune"] == (pytest.approx(flv) if flv is not None else None)
    np.testing.assert_allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5)
    assert res["date"].dt.year.eq(2017).all() and len(res) == meta["n_val"]


@pytest.mark.parametrize("var", VARS)
def test_tune_cell_matches_oracle_and_picks_min_curve(var):
    df = T.spanel(var)
    out, meta, _ = tune(var, df)
    qs = [q for _, _, q in meta["qlike_val"]]
    assert len(qs) == len(H.GRID) * len(H.TEST_NS) and meta["qlike_val_best"] == min(qs)
    pred = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[meta["point"]], meta["n_estimators"], var)[0]
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    cv = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, var)[2]
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)


@pytest.mark.parametrize("var", VARS)
def test_dirty_rows_stay_out_of_regression_and_outputs_finite(var):
    df = T.spanel(var, post=T.dirty)
    with np.errstate(all="ignore"):
        out, meta, res = final(var, df)
        pred, _, coef, floor, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, var)
    assert np.isfinite(out["yhat"]).all() and np.isfinite(res["yhat"]).all() and np.isfinite(meta["har_final"]).all()
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    assert meta["floor_final"] == (pytest.approx(floor) if floor is not None else None)


def tiny_forecast_panel(scale=1e-4):
    """Панель p, где в прогнозном году 2018 у ячейки BBB на 5 днях rv (то есть d0, а позже w0 / m0) ничтожно малы, а в валидационном 2017 — на 5 днях тоже."""
    def post(d):
        for y in (2017, 2018):
            ix = d.index[(d["ticker"] == "BBB") & (d["date"].dt.year == y)][40:45]
            d.loc[ix, ["rv", "rsv_neg"]] = d.loc[ix, ["rv", "rsv_neg"]] * scale  # доля sn0 остаётся в [0, 1]
        return d
    return T.spanel("p", post=post)


def test_floor_from_training_rows_only_and_applied_to_validation_and_forecast_rows():
    df = tiny_forecast_panel()
    out, meta, res = final("p", df)
    pred, d, coef, floor, _, base = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, "p")
    tr = (d["tp5"] < T.jan(2018)).to_numpy()
    assert floor == pytest.approx(np.percentile(d["d0"].to_numpy()[tr], 1.0)) and meta["floor_final"] == pytest.approx(floor)
    assert (d.loc[(d["date"].dt.year == 2018), "d0"] < floor).sum() >= 5  # в прогнозном году есть дни ниже пола
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)  # опора прогнозных строк — с полом
    pv, _, _, flv, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, "p")
    np.testing.assert_allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5)  # и валидационных
    assert meta["floor_tune"] == pytest.approx(flv)
    big = df.copy()  # подмена d0 в годах валидации и прогноза не меняет пол итога
    late = (big["date"] >= T.jan(2018)) & (big["ticker"] == "BBB")
    big.loc[late, "rv"] = big.loc[late, "rv"] * 1e-3
    assert final("p", big)[1]["floor_final"] == meta["floor_final"]
    early = df.copy()  # а подмена в обучающих строках — меняет
    early.loc[(early["date"].dt.year == 2016) & (early["ticker"] == "BBB"), "rv"] *= 1e-3
    assert final("p", early)[1]["floor_final"] != meta["floor_final"]


def test_floor_is_lower_only_large_values_unchanged_and_original_target_kept():
    df = T.spanel("p")
    big = df.copy()
    ix = big.index[(big["ticker"] == "BBB") & (big["date"].dt.year == 2018)][60:65]
    big.loc[ix, "rv"] = big.loc[ix, "rv"] * 1e3  # большие значения сверху не обрезаются: прогноз и опора — как у независимого пересчёта
    out, meta, res = final("p", big)
    pred, d, coef, floor, _, _ = T.oracle(big, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, "p")
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    assert (big.loc[ix, "rv"] > 100 * floor).all()
    assert (out["y"] == np.log(out["rv"] + consts.EPS)).all()  # цель в выходе — исходная, не ограниченная
    pv, dv, _, _, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, "p")
    va = (dv["date"] >= T.jan(2017)) & (dv["date"] < T.jan(2018)) & (dv["tp5"] < T.jan(2018))  # валидация: дата прогноза в 2017, дата цели раньше 2018
    r = dv.loc[va, "y5"].to_numpy()
    yh = pv.loc[dv.loc[va, "date"]].to_numpy()
    ref_q = float(np.mean(r / np.exp(yh) - np.log(r / np.exp(yh)) - 1.0))  # QLIKE по ИСХОДНОМУ RV
    ref_s2 = float(np.var(np.log(r + consts.EPS) - yh, ddof=1))
    meta0 = final("p", df)[1]
    assert meta0["qlike_val_best"] == pytest.approx(ref_q, rel=1e-4) and meta0["s2_val"] == pytest.approx(ref_s2, rel=1e-4)


def test_fit_floors_the_estimation_target_from_below():
    rng = np.random.default_rng(3)
    n = 120
    x = np.exp(rng.normal(size=(n, 3)))
    d = pd.DataFrame({"d0": x[:, 0], "w0": x[:, 1], "m0": x[:, 2], "sn0": 0.5 + 0.1 * rng.normal(size=n)})
    y = 0.2 + 0.5 * np.log(d["d0"]) + 0.3 * np.log(d["w0"]) + 0.1 * np.log(d["m0"]) + 0.02 * rng.normal(size=n)
    y = y.to_numpy().copy()
    y[:3] = -30.0  # RV почти нуль: ln далеко ниже ln пола
    mask = np.ones(n, bool)
    coef, floor = R.fit(d, y, mask, "p")
    f = floor_ref = float(np.percentile(d["d0"], 1.0))
    assert floor == pytest.approx(f)
    xf = np.maximum(d[["d0", "w0", "m0"]].to_numpy(), f)
    X = np.column_stack([np.ones(n), np.log(xf), d["sn0"]])
    ref = np.linalg.lstsq(X, np.maximum(y, np.log(f + consts.EPS)), rcond=None)[0]
    np.testing.assert_allclose(coef, ref, atol=1e-9)
    raw = np.linalg.lstsq(X, y, rcond=None)[0]  # без пола цели коэффициенты другие: тест не пустой
    assert not np.allclose(coef, raw, atol=1e-2) and floor_ref > 0


def test_multi_stage_reads_all_past_anchors_of_its_own_source(tmp_path):
    K.sources(tmp_path, "T17l_5", {2017: K.const_q(1.0, 5.0), 2018: K.const_q(3.0, 2.0)})  # среднее по годам: точка 0 → 2,0; точка 1 → 3,5 (по одному 2018 была бы точка 1)
    K.sources(tmp_path, "T17p_5", {2017: K.const_q(5.0, 1.0), 2018: K.const_q(2.0, 3.0)})
    df = T.spanel("l")
    _, meta, _ = C.run_stage_cell(df, "T12_17l", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, "T17l_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    _, meta2, _ = C.run_stage_cell(df, "T12_17p", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta2["source"] == "T17p_5" and meta2["point"] == 1 and meta2["qlike_val_mean_years"] == pytest.approx(2.0)
    with pytest.raises(Exception):  # якоря 2018 нет у источника — молча по одному году выбирать нельзя
        C.run_stage_cell(df, "T12_17l", "BBB", 5, 2019, T.COLS, H.GRID, 1, tmp_path, True)


def test_multi_stage_picks_mean_over_tickers_not_median(tmp_path):
    K.sources(tmp_path, "T17o_5", {2017: K.skew_q(1.0, 2.5, 5), 2018: K.skew_q(1.0, 2.5, 5)})
    _, meta, _ = C.run_stage_cell(T.spanel("o"), "T12_17o", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta["point"] == 1 and meta["qlike_val_mean_years"] == pytest.approx(2.5)


def test_key_depends_on_stage_source_grid_matrix_and_code(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": K.all_cols()}
    k = lambda c, s: S.key(c, s, "SBER", 5, 2018, tmp_path)  # noqa: E731
    keys = {s: k(ctx, s) for s in S.ST12 if S.ST12[s]["kind"] != "multi"}
    assert len(set(keys.values())) == 6 and k({**ctx, "code": "c2"}, "T17l_5") != keys["T17l_5"] and k({**ctx, "grid": "x"}, "T17l_5") != keys["T17l_5"]
    assert k({**ctx, "matrix": "m2"}, "T17l_5") != keys["T17l_5"]
    assert k(ctx, "T12_17l") is None  # источник не готов (нужны якоря 2017 и 2018)
    for a in (2017, 2018):
        K.write_source(tmp_path, "T17l_5", 5, a, K.const_q(1.0, 2.0))
    k1 = k(ctx, "T12_17l")
    assert k1 and k(ctx, "T12_17p") is None
    js = store.paths("T17l_5", data.TICKERS[0], 5, 2017, tmp_path)[1]  # ключ ячейки источника сменился → ключ ступени сменился
    import json
    js.write_text(json.dumps({**json.loads(js.read_text()), "key": "другой"}))
    assert k(ctx, "T12_17l") != k1
    assert set(S.CODE_FILES) >= {"st12_stages.py", "st12_cell.py", "st12_har.py", "st10_har.py", "st7_cell.py"} and S.code_sha() != store.code_sha()
    assert cell is not None


def test_old_stage_keys_do_not_depend_on_new_modules():
    from models_v2.gl3v.xgbtik import st11_stages
    assert not any(n.startswith("st12_") for n in st11_stages.CODE_FILES + store.CODE_FILES)  # ключи посчитанных ячеек круга 4 и ранее от st12 не зависят
