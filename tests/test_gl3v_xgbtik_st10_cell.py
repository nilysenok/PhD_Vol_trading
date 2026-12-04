"""xgbtik st10 (круг 3, Т15): компоненты дня t, опора на них, ступени, ключ — независимый пересчёт (циклы numpy + МНК + xgboost напрямую).

Известный ответ: без шума и дрейфа ячейка T15_0 восстанавливает цель; итоговая ячейка и ячейка настройки совпадают с `T.oracle` (коэффициенты МНК, fb, деревья на 25 входах);
компоненты — вручную посчитанный ряд, бумаги вперемешку, будущее не влияет; грязные строки (rv ≤ 0, пропуск) не входят в регрессию.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st10_helpers as T
from test_gl3v_xgbtik_st10_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, otchet_vybor, store
from models_v2.gl3v.xgbtik import st10_cell as C, st10_har as R, st10_stages as S

ORDER = ("T15_0", "T15_5", "T12_15", "T15j_0", "T15j_5", "T12_15j")


def all_cols() -> list:
    mk = [f"rv_{ix}_{k}" for ix in ("MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG") for k in range(9)]
    return list(consts.OWN_NAMES) + mk + [f"ext_{i}" for i in range(234 - 23 - len(mk))]


def test_components_known_values_tickers_interleaved_and_early_rows():
    rv = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 0.0, 5.0]
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=8), "ticker": "A", "rv": rv, "jump": [0.5, 1.0, 1.0, 4.0, 8.0, 8.0, 1.0, 5.0]})
    c = R.components(d)
    np.testing.assert_array_equal(c["d0"], rv)
    np.testing.assert_allclose(c["w0"], [1, 1.5, 7 / 3, 3.75, 6.2, 12.4, 12.0, 12.2], atol=1e-12)  # окно 5 дней: t−4…t; ранние — по имеющимся
    np.testing.assert_allclose(c["m0"], np.cumsum(rv) / np.arange(1, 9), atol=1e-12)  # окно 22 дня при истории 8: среднее по имеющимся
    np.testing.assert_allclose(c["j0"], [0.5, 0.5, 0.25, 0.5, 0.5, 0.25, 0.0, 1.0], atol=1e-12)  # rv_t = 0 → j0 = 0
    b = d.assign(ticker="B", rv=[10 * x + 1 for x in rv])
    mixed = pd.concat([d, b]).sort_values(["date", "ticker"]).reset_index(drop=True)  # бумаги вперемешку, по дате
    cm = R.components(mixed)
    for t, ref in (("A", R.components(d)), ("B", R.components(b))):
        np.testing.assert_array_equal(cm[mixed["ticker"] == t].to_numpy(), ref.to_numpy())


J0_EXPECTED = np.array([0.5, 2.0, 0, 0, 0, 0, 0, 0])


def j0_frame() -> pd.DataFrame:
    """Строки с защитой j0: rv = 0, rv < 0, пропуск rv, пропуск jump, переполнение (1e300 / 1e-320), jump = inf."""
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=8), "ticker": "A",
                         "rv": [2.0, 4.0, 0.0, -2.0, np.nan, 4.0, 1e-320, 5.0], "jump": [1.0, 8.0, 1.0, 1.0, 1.0, np.nan, 1e300, np.inf]})


def test_j0_guard_known_values_same_day_and_finite():
    np.testing.assert_array_equal(R.components(j0_frame())["j0"].to_numpy(), J0_EXPECTED)


def test_components_use_only_past_and_current_day():
    df = T.spanel(tickers=("AAA",))
    base = R.components(df)
    k = 700
    df2 = df.copy()
    df2.loc[k + 1:, ["rv", "jump"]] = df2.loc[k + 1:, ["rv", "jump"]] * 7.0  # правим только дни после k
    new = R.components(df2)
    np.testing.assert_array_equal(base.iloc[:k + 1].to_numpy(), new.iloc[:k + 1].to_numpy())
    assert not np.array_equal(base.iloc[k + 1:].to_numpy(), new.iloc[k + 1:].to_numpy())


def test_components_match_independent_loops_on_synthetic_panel():
    df = T.spanel()
    c = R.components(df)
    for t in T.TICKERS:
        ix = df.index[df["ticker"] == t]
        ref = np.column_stack(T.comps_ref(df.loc[ix, "rv"], df.loc[ix, "jump"]))
        np.testing.assert_allclose(c.loc[ix].to_numpy(), ref, atol=1e-12)
    with pytest.raises(ValueError):
        R.components(pd.concat([df, df]))  # индекс не уникален


def test_stage_table_order_sources_and_inputs():
    assert S.ORDER == ORDER and S.CHAINS == {"a": ORDER[:3], "j": ORDER[3:]}
    for st, (kind, jump, src) in zip(ORDER, [("zero", False, None), ("tune", False, None), ("multi", False, "T15_5"),
                                              ("zero", True, None), ("tune", True, None), ("multi", True, "T15j_5")]):
        assert (S.ST10[st]["kind"], S.ST10[st]["jump"], S.ST10[st]["source"]) == (kind, jump, src), st
    ac = all_cols()
    cols = S.cols_of(ac)
    assert len(ac) == 234 and len(cols) == 25 and cols[:23] == consts.stage_cols("T3a", ac) and cols[23:] == ["w0", "m0"] and len(set(cols)) == 25
    with pytest.raises(ValueError):
        S.cols_of(ac + ["w0"])


def test_register_adds_names_and_input_counts(registered):
    assert all(s in consts.STAGES and consts.STAGES[s][1] is False for s in ORDER)
    assert [otchet_vybor.n_inputs(s) for s in ORDER] == [25] * 6


def test_zero_cell_recovers_exact_target_without_noise():
    df = T.spanel(noise=0.0, drift=0.0)
    out, meta, res = C.run_stage_cell(df, "T15j_0", "BBB", 5, 2018, T.COLS, H.GRID)  # цель содержит j0 → точна только опора со скачком
    np.testing.assert_allclose(out["yhat"], np.log(out["rv"] + consts.EPS), atol=1e-6)
    assert meta["n_estimators"] == 0 and meta["point"] is None and meta["jump"] is True
    np.testing.assert_allclose(meta["har_final"], T.COEF["BBB"], atol=1e-6)  # (a, b, c, d, e) цели
    assert len(res) == meta["n_val"] and res["date"].dt.year.eq(2017).all()
    out, meta, _ = C.run_stage_cell(df, "T15_0", "BBB", 5, 2018, T.COLS, H.GRID)
    assert len(meta["har_final"]) == 4 and meta["jump"] is False and np.isfinite(out["yhat"]).all()


@pytest.mark.parametrize("jump", [False, True])
def test_zero_cell_equals_oracle_base(jump):
    df = T.spanel()
    out, meta, _ = C.run_stage_cell(df, "T15j_0" if jump else "T15_0", "BBB", 5, 2018, T.COLS, H.GRID)
    _, d, coef, _, base = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 2, jump=jump)
    te = ((d["date"] >= T.jan(2018)) & (d["date"] < T.jan(2019))).to_numpy()
    np.testing.assert_allclose(out["yhat"], base[te], atol=1e-9)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)


@pytest.mark.parametrize("jump", [False, True])
def test_final_cell_matches_independent_oracle(jump):
    df, st = T.spanel(), "T12_15j" if jump else "T12_15"
    out, meta, res = T.final(C, st, df)
    pred, d, coef, fb, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, jump=jump)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["fallback_final"] == pytest.approx(fb) and meta["jump"] is jump and meta["n_features"] == 9
    assert meta["n_train_final"] == int((d["tp5"] < T.jan(2018)).sum()) and set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all()
    pv, dv, cv, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, jump=jump)  # остатки валидации — модель без года Y−1
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)
    np.testing.assert_allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5)
    assert res["date"].dt.year.eq(2017).all() and len(res) == meta["n_val"]


@pytest.mark.parametrize("jump", [False, True])
def test_tune_cell_matches_oracle_and_picks_min_curve(jump):
    df = T.spanel()
    out, meta, _ = T.tune(C, "T15j_5" if jump else "T15_5", df)
    qs = [q for _, _, q in meta["qlike_val"]]
    assert len(qs) == len(H.GRID) * len(H.TEST_NS) and meta["qlike_val_best"] == min(qs)
    pred, _, _, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[meta["point"]], meta["n_estimators"], jump=jump)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    cv = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, jump=jump)[2]
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)


def test_dirty_rows_stay_out_of_regression_and_outputs_finite():
    df = T.spanel(post=T.dirty)
    with np.errstate(all="ignore"):
        out, meta, res = T.final(C, "T12_15j", df)
        pred, d, coef, fb, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, jump=True)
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


def test_multi_stage_reads_all_past_anchors_of_its_own_source(tmp_path):
    # T15_5: среднее по годам 2017–2018: точка 0 → 2,0; точка 1 → 3,5 (по одному 2018 году выбрана была бы точка 1); T15j_5 — наоборот
    for y, q, qj in ((2017, (1.0, 5.0), (5.0, 1.0)), (2018, (3.0, 2.0), (2.0, 3.0))):
        write_source(tmp_path, "T15_5", 5, y, q)
        write_source(tmp_path, "T15j_5", 5, y, qj)
    df = T.spanel()
    _, meta, _ = C.run_stage_cell(df, "T12_15", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, "T15_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    _, meta2, _ = C.run_stage_cell(df, "T12_15j", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path, True)
    assert meta2["source"] == "T15j_5" and meta2["point"] == 1 and meta2["qlike_val_mean_years"] == pytest.approx(2.0)
    with pytest.raises(Exception):  # якоря 2018 нет у источника — молча по одному году выбирать нельзя
        C.run_stage_cell(df, "T12_15", "BBB", 5, 2019, T.COLS, H.GRID, 1, tmp_path, True)


def test_key_depends_on_stage_source_grid_matrix_and_code(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": all_cols()}
    k = lambda c, s: S.key(c, s, "SBER", 5, 2018, tmp_path)  # noqa: E731
    keys = {s: k(ctx, s) for s in S.ST10 if S.ST10[s]["kind"] != "multi"}
    assert len(set(keys.values())) == 4 and k({**ctx, "code": "c2"}, "T15_5") != keys["T15_5"] and k({**ctx, "grid": "x"}, "T15_5") != keys["T15_5"]
    assert k({**ctx, "matrix": "m2"}, "T15_5") != keys["T15_5"]
    assert k(ctx, "T12_15") is None  # источник не готов (нужны якоря 2017 и 2018)
    for a in (2017, 2018):
        write_source(tmp_path, "T15_5", 5, a, (1.0, 2.0))
    k1 = k(ctx, "T12_15")
    assert k1 and k(ctx, "T12_15j") is None
    js = store.paths("T15_5", data.TICKERS[0], 5, 2017, tmp_path)[1]  # ключ ячейки источника сменился → ключ ступени сменился
    js.write_text(json.dumps({**json.loads(js.read_text()), "key": "другой"}))
    assert k(ctx, "T12_15") != k1
    assert set(S.CODE_FILES) >= {"st10_stages.py", "st10_cell.py", "st10_har.py", "st7_cell.py"} and S.code_sha() != store.code_sha()
