"""xgbtik st11 (круг 4, Т16): компоненты q0 / sn0 / mk0, опора на них, ступени, ключ — независимый пересчёт (циклы numpy + МНК + xgboost напрямую).

Известный ответ: без шума и дрейфа ячейка T16x_0 восстанавливает цель (коэффициенты опоры = коэффициенты цели); итоговая ячейка и ячейка настройки совпадают с `T.oracle`
(коэффициенты МНК, mu, fb, деревья на входах варианта); компоненты — вручную посчитанный ряд (окно 66 дней, бумаги вперемешку), будущее не влияет; грязные строки
(rv ≤ 0, пропуск, rv_IMOEX ≤ 0 / пропуск) не ломают регрессию; пропуск рыночного регрессора заменён средним по ОБУЧАЮЩИМ строкам.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_helpers as T
from test_gl3v_xgbtik_st11_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, store
from models_v2.gl3v.xgbtik import st11_cell as C, st11_har as R, st11_stages as S

VARS = ("q", "s", "r")


def all_cols() -> list:
    mk = [f"rv_{ix}_{k}" for ix in ("MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG") for k in range(9)]
    return list(consts.OWN_NAMES) + mk + [f"ext_{i}" for i in range(234 - 23 - len(mk))]


def final(var, df, stage=None, ticker="BBB", h=5, year=2018, n=4, pt=0):
    return C.final_cell(df, stage or T.STAGE[var][2], ticker, h, year, T.COLS, H.GRID, pt, n, 1, True)


def tune(var, df, ticker="BBB", h=5, year=2018):
    return C.tune_cell(df, T.STAGE[var][1], ticker, h, year, T.COLS, H.GRID, 1, H.TEST_NS)


def test_components_known_values_window_66_tickers_interleaved_and_guards():
    n = 80
    rv = np.linspace(1.0, 9.0, n) ** 2
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "ticker": "A", "rv": rv, "rsv_neg": rv * 0.25, "rv_IMOEX": np.arange(1.0, n + 1)})
    c = R.components(d)
    q_ref = [rv[max(0, i - 65):i + 1].mean() for i in range(n)]  # t−65…t: 66 дней, ранние — по имеющимся
    np.testing.assert_allclose(c["q0"], q_ref, atol=1e-10)
    assert c["q0"].iloc[66] != pytest.approx(np.mean(rv[0:67])) and c["q0"].iloc[65] == pytest.approx(rv[:66].mean())  # день t−66 из окна выпал, t включён
    np.testing.assert_allclose(c["sn0"], 0.25, atol=1e-12)
    np.testing.assert_array_equal(c["mk0"], np.arange(1.0, n + 1))  # значение дня t: строка t, без сдвига
    b = d.assign(ticker="B", rv=[10 * x + 1 for x in rv], rv_IMOEX=np.arange(1.0, n + 1))
    mixed = pd.concat([d, b]).sort_values(["date", "ticker"]).reset_index(drop=True)  # бумаги вперемешку, по дате
    cm = R.components(mixed)
    for t, ref in (("A", R.components(d)), ("B", R.components(b))):
        np.testing.assert_array_equal(cm[mixed["ticker"] == t].to_numpy(), ref.to_numpy())


SN_EXPECTED = np.array([0.25, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])


def sn_frame() -> pd.DataFrame:
    """Строки с защитой sn0: rv = 0, rv < 0, пропуск rv, пропуск rsv_neg, переполнение (1e300 / 1e-320), rsv_neg = inf."""
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=8), "ticker": "A", "rv": [2.0, 4.0, 0.0, -2.0, np.nan, 4.0, 1e-320, 5.0],
                         "rsv_neg": [0.5, 3.0, 1.0, 1.0, 1.0, np.nan, 1e300, np.inf], "rv_IMOEX": 1.0})


def test_sn0_guard_known_values_same_day_and_finite():
    np.testing.assert_array_equal(R.components(sn_frame())["sn0"].to_numpy(), SN_EXPECTED)


def test_components_use_only_past_and_current_day():
    df = T.spanel(tickers=("AAA",))
    base = R.components(df)
    k = 700
    df2 = df.copy()
    df2.loc[k + 1:, ["rv", "rsv_neg"]] = df2.loc[k + 1:, ["rv", "rsv_neg"]] * 7.0  # правим только дни после k
    new = R.components(df2)
    cols = ["d0", "w0", "m0", "q0", "sn0"]
    np.testing.assert_array_equal(base.iloc[:k + 1][cols].to_numpy(), new.iloc[:k + 1][cols].to_numpy())
    assert not np.array_equal(base.iloc[k + 1:][cols].to_numpy(), new.iloc[k + 1:][cols].to_numpy())


def test_components_match_independent_loops_on_synthetic_panel():
    df = T.spanel(post=T.dirty)
    c = R.components(df)
    for t in T.TICKERS:
        ix = df.index[df["ticker"] == t]
        sub = df.loc[ix].sort_values("date")
        ref = T.comps11(sub["rv"], sub["rsv_neg"], sub["rv_IMOEX"])
        got = c.loc[sub.index]
        for k, v in ref.items():
            np.testing.assert_allclose(got[k].to_numpy(), v, atol=1e-12, equal_nan=True, err_msg=k)
    with pytest.raises(ValueError):
        R.components(pd.concat([df, df]))  # индекс не уникален


def test_stage_table_order_sources_and_inputs():
    assert S.ORDER == tuple(s for v in VARS for s in T.STAGE[v]) and S.CHAINS == {v: T.STAGE[v] for v in VARS}
    for v in VARS:
        zero, tuned, multi = T.STAGE[v]
        assert [(S.ST11[s]["kind"], S.ST11[s]["var"], S.ST11[s]["source"]) for s in (zero, tuned, multi)] == [("zero", v, None), ("tune", v, None), ("multi", v, tuned)]
    ac = all_cols()
    own = consts.stage_cols("T3a", ac)
    assert len(ac) == 234 and len(own) == 23
    assert S.cols_of("q", ac) == own + ["w0", "m0", "q0"] and len(S.cols_of("q", ac)) == 26
    assert S.cols_of("s", ac) == S.cols_of("r", ac) == own + ["w0", "m0"] and S.n_inputs("s") == 25 and S.n_inputs("q") == 26
    with pytest.raises(ValueError):
        S.cols_of("q", ac + ["q0"])


def test_register_adds_names_and_input_counts(registered):
    assert all(s in consts.STAGES and consts.STAGES[s][1] is False for s in S.ORDER)
    assert [otchet_vybor.n_inputs(s) for s in S.ORDER] == [26] * 3 + [25] * 6


@pytest.mark.parametrize("var", VARS)
def test_zero_cell_recovers_exact_target_without_noise(var):
    df = T.spanel(var, noise=0.0, drift=0.0)
    out, meta, res = C.run_stage_cell(df, T.STAGE[var][0], "BBB", 5, 2018, T.COLS, H.GRID)
    np.testing.assert_allclose(out["yhat"], np.log(out["rv"] + consts.EPS), atol=1e-6)
    np.testing.assert_allclose(meta["har_final"], (*T.COEF["BBB"], T.E[var]), atol=1e-6)  # (a, b, c, d, e) цели
    assert meta["n_estimators"] == 0 and meta["point"] is None and meta["var"] == var and len(res) == meta["n_val"] and res["date"].dt.year.eq(2017).all()


@pytest.mark.parametrize("var", VARS)
def test_zero_cell_equals_oracle_base(var):
    df = T.spanel(var)
    out, meta, _ = C.run_stage_cell(df, T.STAGE[var][0], "BBB", 5, 2018, T.COLS, H.GRID)
    _, d, coef, mu, _, base = T.oracle(df, "BBB", 5, 2018, T.TREE[var], H.GRID[0], 2, var)
    te = ((d["date"] >= T.jan(2018)) & (d["date"] < T.jan(2019))).to_numpy()
    np.testing.assert_allclose(out["yhat"], base[te], atol=1e-9)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["mu_final"] == pytest.approx(mu)


@pytest.mark.parametrize("var", VARS)
def test_final_cell_matches_independent_oracle(var):
    df = T.spanel(var)
    out, meta, res = final(var, df)
    pred, d, coef, mu, fb, _ = T.oracle(df, "BBB", 5, 2018, T.TREE[var], H.GRID[0], 4, var)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["fallback_final"] == pytest.approx(fb) and meta["var"] == var and meta["n_features"] == 7 + len(S.TREE_EXTRA[var]) and meta["mu_final"] == pytest.approx(mu)
    assert meta["n_train_final"] == int((d["tp5"] < T.jan(2018)).sum()) and set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all()
    pv, _, cv, muv, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE[var], H.GRID[0], 4, var)  # остатки валидации — модель без года Y−1
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)
    assert meta["mu_tune"] == pytest.approx(muv)
    np.testing.assert_allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5)
    assert res["date"].dt.year.eq(2017).all() and len(res) == meta["n_val"]


@pytest.mark.parametrize("var", VARS)
def test_tune_cell_matches_oracle_and_picks_min_curve(var):
    df = T.spanel(var)
    out, meta, _ = tune(var, df)
    qs = [q for _, _, q in meta["qlike_val"]]
    assert len(qs) == len(H.GRID) * len(H.TEST_NS) and meta["qlike_val_best"] == min(qs)
    pred = T.oracle(df, "BBB", 5, 2018, T.TREE[var], H.GRID[meta["point"]], meta["n_estimators"], var)[0]
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    cv = T.oracle(df, "BBB", 5, 2017, T.TREE[var], H.GRID[0], 2, var)[2]
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)


@pytest.mark.parametrize("var", VARS)
def test_dirty_rows_stay_out_of_regression_and_outputs_finite(var):
    df = T.spanel(var, post=T.dirty)
    with np.errstate(all="ignore"):
        out, meta, res = final(var, df)
        pred, _, coef, mu, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE[var], H.GRID[0], 4, var)
    assert np.isfinite(out["yhat"]).all() and np.isfinite(res["yhat"]).all() and np.isfinite(meta["har_final"]).all()
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    assert meta["mu_final"] == pytest.approx(mu)


def test_market_gap_is_filled_with_mean_of_training_rows_only():
    df = T.spanel("r", mk_nan=0.15, seed=7)
    d = df[(df["ticker"] == "BBB") & df["y5"].notna()]
    allm, trm = np.log(d["rv_IMOEX"].dropna()).mean(), np.log(d.loc[d["tp5"] < T.jan(2018), "rv_IMOEX"].dropna()).mean()
    assert abs(allm - trm) > 0.3 and df.loc[df["date"].dt.year == 2018, "rv_IMOEX"].isna().sum() > 10  # «все строки» — иное число; пропуски есть и в году прогноза
    out, meta, _ = final("r", df)
    pred, _, coef, mu, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE["r"], H.GRID[0], 4, "r")
    assert meta["mu_final"] == pytest.approx(trm) and mu == pytest.approx(trm)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    z, mz, _ = C.zero_cell(df, "T16r_0", "BBB", 5, 2018, T.COLS)  # без деревьев: ŷ строки с пропуском = опора с mu, а не NaN и не выброс строки
    assert np.isfinite(z["yhat"]).all() and len(z) == meta["n_test"]
    swapped = df.copy()
    late = swapped["date"] >= T.jan(2018)
    swapped.loc[late, "rv_IMOEX"] = swapped.loc[late, "rv_IMOEX"] * 50.0  # подмена уровня индекса в году прогноза: mu и коэффициенты те же
    ms = C.zero_cell(swapped, "T16r_0", "BBB", 5, 2018, T.COLS)[1]
    assert ms["mu_final"] == mz["mu_final"] and ms["har_final"] == mz["har_final"]


def write_source(root, stage, h, year, q_by_ticker):
    """Ячейки источника (17 бумаг): q_by_ticker[i] = (потеря точки 0, потеря точки 1) бумаги i; json + пустой parquet."""
    for i, t in enumerate(data.TICKERS):
        q = q_by_ticker[i]
        pq, js = store.paths(stage, t, h, year, root)
        pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        pt = 0 if q[0] <= q[1] else 1
        js.write_text(json.dumps({"stage": stage, "ticker": t, "h": h, "year": year, "point": pt, "params": H.GRID[pt], "n_val": 100,
                                  "key": f"{stage}{year}", "qlike_val": [[0, 2, q[0]], [0, 4, q[0]], [1, 2, q[1]], [1, 4, q[1]]]}))


def sources(root, stage, per_year):
    for y, qs in per_year.items():
        write_source(root, stage, 5, y, qs)


def const_q(a, b):
    return [(a, b)] * len(data.TICKERS)


def skew_q(a, b, k):
    """17 бумаг: у k бумаг точка 0 очень плоха (потеря 9), у остальных — a; точка 1 — b у всех. Среднее и медиана точки 0 расходятся."""
    return [(9.0, b) if i < k else (a, b) for i in range(len(data.TICKERS))]


def test_multi_stage_reads_all_past_anchors_of_its_own_source(tmp_path):
    # T16q_5: среднее по годам 2017–2018: точка 0 → 2,0; точка 1 → 3,5 (по одному 2018 году выбрана была бы точка 1); T16s_5 — наоборот
    sources(tmp_path, "T16q_5", {2017: const_q(1.0, 5.0), 2018: const_q(3.0, 2.0)})
    sources(tmp_path, "T16s_5", {2017: const_q(5.0, 1.0), 2018: const_q(2.0, 3.0)})
    df = T.spanel("q")
    _, meta, _ = C.run_stage_cell(df, "T12_16q", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, "T16q_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    _, meta2, _ = C.run_stage_cell(df, "T12_16s", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta2["source"] == "T16s_5" and meta2["point"] == 1 and meta2["qlike_val_mean_years"] == pytest.approx(2.0)
    with pytest.raises(Exception):  # якоря 2018 нет у источника — молча по одному году выбирать нельзя
        C.run_stage_cell(df, "T12_16q", "BBB", 5, 2019, T.COLS, H.GRID, 1, tmp_path, True)


def test_multi_stage_picks_mean_over_tickers_not_median(tmp_path):
    # 5 бумаг из 17 с потерей 9 у точки 0: среднее точки 0 = (5·9 + 12·1)/17 ≈ 3,35 > 2,5 точки 1; медиана точки 0 = 1 < 2,5
    sources(tmp_path, "T16q_5", {2017: skew_q(1.0, 2.5, 5), 2018: skew_q(1.0, 2.5, 5)})
    _, meta, _ = C.run_stage_cell(T.spanel("q"), "T12_16q", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta["point"] == 1 and meta["qlike_val_mean_years"] == pytest.approx(2.5)


def test_key_depends_on_stage_source_grid_matrix_and_code(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": all_cols()}
    k = lambda c, s: S.key(c, s, "SBER", 5, 2018, tmp_path)  # noqa: E731
    keys = {s: k(ctx, s) for s in S.ST11 if S.ST11[s]["kind"] != "multi"}
    assert len(set(keys.values())) == 6 and k({**ctx, "code": "c2"}, "T16q_5") != keys["T16q_5"] and k({**ctx, "grid": "x"}, "T16q_5") != keys["T16q_5"]
    assert k({**ctx, "matrix": "m2"}, "T16q_5") != keys["T16q_5"]
    assert k(ctx, "T12_16q") is None  # источник не готов (нужны якоря 2017 и 2018)
    for a in (2017, 2018):
        write_source(tmp_path, "T16q_5", 5, a, const_q(1.0, 2.0))
    k1 = k(ctx, "T12_16q")
    assert k1 and k(ctx, "T12_16s") is None
    js = store.paths("T16q_5", data.TICKERS[0], 5, 2017, tmp_path)[1]  # ключ ячейки источника сменился → ключ ступени сменился
    js.write_text(json.dumps({**json.loads(js.read_text()), "key": "другой"}))
    assert k(ctx, "T12_16q") != k1
    assert set(S.CODE_FILES) >= {"st11_stages.py", "st11_cell.py", "st11_har.py", "st10_har.py", "st7_cell.py"} and S.code_sha() != store.code_sha()
