"""xgbtik st7 (Т13, опора — линейная HAR своей бумаги): синтетика с известным ответом.

Цель ln RV_{t+h} = a + b·ln(rv_d) + c·ln(rv_w) + d·ln(rv_m) (+ шум, + дрейф по годам) со СВОИМИ коэффициентами у каждой бумаги.
Шум-0: верная ячейка даёт ŷ = y, QLIKE и s² равны нулю — любое искажение опоры видно. Дрейф: коэффициенты МНК сверяются с независимым lstsq по строкам
своих окон (обучение настройки / итоговое); экстраполяция: в прогнозном году уровень в десятки раз выше исторического максимума — прогноз следует линейно.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import cell, consts, store
from models_v2.gl3v.xgbtik import st7_cell as C
from models_v2.gl3v.xgbtik import st7_har as R
from models_v2.gl3v.xgbtik import st7_stages as S

COLS = ["rv_d", "rv_w", "rv_m", "jump"]
COEF = {"AAA": (0.5, 0.6, 0.2, 0.1), "BBB": (-0.3, 0.2, 0.5, 0.3), "CCC": (1.0, 0.1, 0.1, 0.7)}
EPS = consts.EPS
TICKERS = ("AAA", "BBB", "CCC")


def jan(y):
    return pd.Timestamp(y, 1, 1)


def spanel(tickers=TICKERS, start="2014-06-09", end="2020-12-31", seed=5, noise=0.0, drift=0.0, pre=None, post=None):
    """rv_d, rv_w, rv_m, jump > 0; y{h} = exp(цель) — RV дня t+h, tp{h} — дата цели. pre — правка признаков до цели, post — после."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    parts = [pd.DataFrame({"date": dates, "ticker": t, **{c: np.exp(rng.normal(0.3 * k, 0.5, len(dates))) for c in COLS}})
             for k, t in enumerate(tickers)]
    df = pd.concat(parts, ignore_index=True)
    if pre is not None:
        df = pre(df)
    a, b, c, d = (df["ticker"].map(lambda t, i=i: COEF[t][i]) for i in range(4))
    tgt = a + b * np.log(df["rv_d"]) + c * np.log(df["rv_w"]) + d * np.log(df["rv_m"]) + drift * (df["date"].dt.year - 2014)
    tgt = tgt + (rng.normal(0, noise, len(df)) if noise else 0.0)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"] = tp
        df[f"y{h}"] = np.exp(tgt).where(tp.notna())
    return df if post is None else post(df)


def tune(df, ticker="BBB", h=5, year=2018, ns=H.TEST_NS, cellmod=C):
    return cellmod.tune_cell(df, "T13_a", ticker, h, year, COLS, H.GRID, 1, ns)


def common(df, ticker="BBB", h=5, year=2018, cellmod=C):
    return cellmod.final_cell(df, "T6_13_a", ticker, h, year, COLS, H.GRID, 1, 4, 1, True)


def zero(df, ticker="BBB", h=5, year=2018, cellmod=C):
    return cellmod.zero_cell(df, "T13_0", ticker, h, year, COLS)


def brute(df, ticker, h, mask_fn):
    """Независимый МНК по строкам бумаги с маской по (date, tp) → (коэффициенты, функция прогноза строк)."""
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()].reset_index(drop=True)
    X = np.column_stack([np.ones(len(d))] + [np.log(d[c].to_numpy()) for c in R.HAR])
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    ok = mask_fn(d)
    coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return coef, d, X @ coef


def exact(out, meta, tol=1e-8):
    return (np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], out["y"], atol=1e-4) and meta["s2_tr"] < tol
            and meta["s2_val"] < tol and meta["qlike_val_best"] < tol)


def test_stage_table_and_inputs():
    assert S.ORDER == ("T13_0", "T13_a", "T6_13_a", "T13_5a", "T12_13_a")
    assert S.ST7["T6_13_a"] == ("common", "K8", "T13_a") and S.ST7["T12_13_a"] == ("multi", "K34", "T13_5a")
    assert R.HAR == ("rv_d", "rv_w", "rv_m") and len(S.cols_of(list(consts.OWN_NAMES) + ["x"])) == 23
    S.register()
    assert all(consts.STAGES[s] == ("OWN", False, None) for s in S.ORDER)


def test_har_known_answer_zero_cell_recovers_coefficients_and_target():
    out, meta, res = zero(spanel(noise=0.05, seed=3), "CCC")
    np.testing.assert_allclose(meta["har_final"], COEF["CCC"], atol=0.03)
    assert abs((out["yhat"] - out["y"]).mean()) < 0.02 and (out["yhat"] - out["y"]).std() < 0.07
    assert set(out["ticker"]) == {"CCC"} and out["date"].dt.year.eq(2018).all() and meta["n_estimators"] == 0


@pytest.mark.parametrize("ticker", TICKERS)
def test_noise_free_cells_are_exactly_the_har(ticker):
    df = spanel()
    for out, meta, res in (zero(df, ticker), tune(df, ticker), common(df, ticker)):
        assert set(out["ticker"]) == {ticker} and exact(out, meta), meta["stage"]
        np.testing.assert_allclose(meta["har_final"], COEF[ticker], atol=1e-8)
        np.testing.assert_allclose(meta["har_tune"], COEF[ticker], atol=1e-8)


def test_tune_curve_is_exact_at_every_point():
    _, meta, _ = tune(spanel())
    assert all(q < 1e-8 for _, _, q in meta["qlike_val"]) and len(meta["qlike_val"]) == len(H.GRID) * len(H.TEST_NS)


@pytest.mark.parametrize("ticker", ["AAA", "CCC"])
def test_coefficients_use_only_own_training_rows_known_answer(ticker):
    df = spanel(noise=0.1, drift=0.4, seed=11)
    for fn in (tune, common):
        _, meta, _ = fn(df, ticker)
        ctune, *_ = brute(df, ticker, 5, lambda d: (d["tp5"] < jan(2017)).to_numpy())
        cfin, d, pred = brute(df, ticker, 5, lambda d: (d["tp5"] < jan(2018)).to_numpy())
        np.testing.assert_allclose(meta["har_tune"], ctune, atol=1e-9)
        np.testing.assert_allclose(meta["har_final"], cfin, atol=1e-9)
        cval, *_ = brute(df, ticker, 5, lambda d: (d["tp5"] < jan(2019)).to_numpy())  # с прогнозным годом
        cval2, *_ = brute(df, ticker, 5, lambda d: (d["tp5"] < jan(2018)).to_numpy())
        assert abs(cval[0] - cfin[0]) > 0.05 and abs(cval2[0] - ctune[0]) > 0.05  # данные различают окна
    out, meta, _ = zero(df, ticker)
    te = (d["date"] >= jan(2018)) & (d["date"] < jan(2019))
    np.testing.assert_allclose(out["yhat"], pred[te.to_numpy()], atol=1e-9)  # ŷ = опора итоговой регрессии, строки прогнозного года


def test_other_tickers_coefficients_differ_from_pooled():
    df = spanel()
    pooled = np.mean([zero(df, t)[1]["har_final"] for t in TICKERS], axis=0)
    assert not np.allclose(pooled, COEF["BBB"], atol=0.05) and not np.allclose(zero(df, "AAA")[1]["har_final"], COEF["BBB"], atol=0.05)


def test_nonpositive_missing_and_inf_rows_are_excluded_and_filled_by_mean():
    def dirty(d):
        d.loc[d.index[::7], "rv_d"] = 0.0
        d.loc[d.index[3::11], "rv_w"] = np.nan
        d.loc[d.index[5::13], "rv_m"] = np.inf
        d.loc[d.index[2::17], "rv_m"] = -1.0
        return d
    df = spanel(post=dirty)
    out, meta, res = zero(df)
    assert np.isfinite(out["yhat"]).all() and np.isfinite(res["yhat"]).all()
    np.testing.assert_allclose(meta["har_final"], COEF["BBB"], atol=1e-8)  # грязные строки в регрессию не вошли
    d = df[df["ticker"] == "BBB"].set_index("date").loc[out["date"]]
    bad = ~R.usable(d.reset_index())
    assert bad.sum() > 20 and np.allclose(out["yhat"].to_numpy()[bad], meta["fallback_final"], atol=1e-9)
    np.testing.assert_allclose(R.predict(d.reset_index(), np.array(COEF["BBB"]), 7.0)[bad], 7.0)


def test_har_helpers_edge_cases():
    d = pd.DataFrame({"rv_d": [1.0, 2.0], "rv_w": [1.0, 2.0], "rv_m": [1.0, 2.0]})
    assert R.fit(d, np.zeros(2), np.array([True, True])) is None  # меньше MIN_ROWS
    np.testing.assert_array_equal(R.predict(d, None, -3.0), [-3.0, -3.0])
    assert R.predict(d.iloc[:0], np.zeros(4), 1.0).shape == (0,)


def test_zero_trees_return_exactly_base_margin_and_tuned_cell_adds_trees_to_it():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.random((60, 3)), columns=["a", "b", "c"])
    bm = rng.normal(size=60)
    dm = C._dm(X, ["a", "b", "c"], rng.normal(size=60).astype(np.float32), bm)
    np.testing.assert_array_equal(C._train(H.GRID[0], dm, 0, 1).predict(dm), bm.astype(np.float32))
    b5 = C._train(H.GRID[0], dm, 5, 1)  # base_score = 0: прогноз = маржа + деревья
    plain = C._dm(X, ["a", "b", "c"], None, None)
    np.testing.assert_allclose(b5.predict(dm) - bm, b5.predict(plain), atol=1e-5)


def test_extrapolation_follows_linear_har_above_historical_maximum():
    def hit(d):  # в прогнозном году 2019 уровни rv_d в 60 раз выше (ln +4,1), цель — линейная функция этих уровней
        d.loc[d["date"] >= jan(2019), "rv_d"] *= 60.0
        return d
    df = spanel(tickers=("AAA",), end="2019-12-31", noise=0.1, pre=hit)
    hist = df.loc[df["date"] < jan(2019), "y1"].dropna()
    ns = (20, 40)
    for out in (C.tune_cell(df, "T13_a", "AAA", 1, 2019, COLS, H.GRID, 1, ns)[0], C.zero_cell(df, "T13_0", "AAA", 1, 2019, COLS)[0]):
        assert out["y"].mean() > np.log(hist.max()) + 0.5  # прогнозный год действительно выше любого прошлого значения
        assert abs((out["yhat"] - out["y"]).mean()) < 0.15
    base = cell.run_cell(df.assign(ticker="AAA"), "T3a", "AAA", 1, 2019, COLS, H.GRID, 1, ns)[0]
    assert (base["yhat"] - base["y"]).mean() < -0.8  # без опоры деревья не выходят за историю


def test_residual_file_matches_s2_val_and_validation_year():
    df = spanel(noise=0.1, seed=7)
    for fn in (zero, tune, common):
        out, meta, res = fn(df)
        assert res["date"].dt.year.eq(2017).all() and len(res) == meta["n_val"]
        assert np.var((res["y"] - res["yhat"])[res["rv"] > 0], ddof=1) == pytest.approx(meta["s2_val"], rel=1e-9)


def test_key_depends_on_source_and_code_includes_st7_files(tmp_path):
    ctx = {"matrix": "m", "grids": {"K8": "g8", "K34": "g34"}, "code": "c", "cols": list(consts.OWN_NAMES)}
    assert S.key(ctx, "T13_a", "SBER", 5, 2018, tmp_path) != S.key(ctx, "T13_0", "SBER", 5, 2018, tmp_path)
    assert S.key({**ctx, "code": "c2"}, "T13_a", "SBER", 5, 2018, tmp_path) != S.key(ctx, "T13_a", "SBER", 5, 2018, tmp_path)
    assert S.key({**ctx, "grids": {"K8": "x", "K34": "g34"}}, "T13_a", "SBER", 5, 2018, tmp_path) != S.key(ctx, "T13_a", "SBER", 5, 2018, tmp_path)
    assert S.key(ctx, "T6_13_a", "SBER", 5, 2018, tmp_path) is None and S.key(ctx, "T12_13_a", "SBER", 5, 2018, tmp_path) is None
    assert S.CODE_FILES == ("st7_stages.py", "st7_cell.py", "st7_har.py", "st2_cell.py", "st6_pick.py") and store.code_sha() != S.code_sha()
