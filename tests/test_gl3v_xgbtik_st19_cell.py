"""xgbtik st19 (круг 7, лист Л5): ячейки Т20ц (цель — средняя RV дней t+1…t+h; поправка — средний остаток; цель метрики — RV одного дня t+h).

Независимый пересчёт `oracle` — явные циклы numpy + МНК + xgboost напрямую, без кода пакета: средняя цель циклом, опора gp (пол d0, границы v0, МНК) по обучающим строкам, деревья с base_margin,
средний остаток по строкам обучения. Панель — T12.spanel (y_h там — свой ряд, не среднее: «цель метрики — RV дня t+h», а не среднее, различимо).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T14
import xgboost as xgb
from test_gl3v_xgbtik_st14_helpers import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, st14_stages as S14, st19_cell as C

EPS = consts.EPS
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)


def panel19(post=None):
    return T12.spanel("p", noise=0.05, post=post)


@pytest.fixture
def gains(tmp_path, eight):  # noqa: F811
    """Корень ячеек с total_gain якоря 2017; K_SEL = 3 (в миниатюре 7 собственных); возвращает корень; K_SEL восстанавливается."""
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    k = S14.K_SEL
    S14.K_SEL = 3
    yield cells
    S14.K_SEL = k


def rows_of(df, ticker, h):
    """(d — строки с y_h и компонентами, mean_ln — ln(средняя цель) циклом или NaN): ряд бумаги, средняя по y1 строк t…t+h−1 явным циклом."""
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in T12.comps12(full["rv"], full["rsv_neg"], full["volume"]).items():
        full[k] = v
    y1, n = full["y1"].to_numpy(float), len(full)
    mean = np.array([np.mean(y1[i:i + h]) if i + h <= n and np.isfinite(y1[i:i + h]).all() else np.nan for i in range(n)])
    full["mean"] = mean
    d = full[full[f"y{h}"].notna()].reset_index(drop=True)
    return d, np.log(d["mean"].to_numpy(float) + EPS)


def base_gp(d, ym, tr):
    """Опора Т18gp по средней цели явными циклами: (ln опоры всех строк, коэффициенты, fallback, границы v0); оценка — по строкам tr."""
    d0 = d["d0"].to_numpy(float)
    floor = float(np.percentile(np.sort(d0[tr & np.isfinite(d0)]), 1.0))
    x = np.maximum(d[["d0", "w0", "m0"]].to_numpy(float), floor)
    v = d["v0"].to_numpy(float)
    lo, hi = v[tr].min(), v[tr].max()
    ok = np.isfinite(x).all(axis=1) & (x > 0).all(axis=1) & np.isfinite(d["sn0"].to_numpy(float))
    X = np.column_stack([np.ones(len(d)), np.log(np.where(ok[:, None], x, 1.0)), np.where(ok, d["sn0"].to_numpy(float), 0.0), np.clip(v, lo, hi)])
    fit = tr & ok
    coef = np.linalg.lstsq(X[fit], np.maximum(ym, np.log(floor + EPS))[fit], rcond=None)[0]
    fb = float(np.mean(ym[tr]))
    with np.errstate(all="ignore"):
        return np.where(ok, X @ coef, fb), coef, fb, (lo, hi)


def day_resid(d, h, mask, pred):
    rv = d[f"y{h}"].to_numpy(float)
    ok = mask & (rv > 0)
    return float(np.mean((np.log(rv + EPS) - pred)[ok]))


def masks(d, h, gran):
    tr = ((d[f"tp{h}"] < T12.jan(gran)).to_numpy())
    return tr


def oracle_zero(df, ticker, h, gran):
    """(прогноз всех строк ŷ* итоговой модели, коэффициенты, средний остаток, обуч. маска)."""
    d, ym = rows_of(df, ticker, h)
    tr = masks(d, h, gran) & np.isfinite(ym)
    base, coef, fb, _ = base_gp(d, np.where(np.isfinite(ym), ym, 0.0), tr)
    b = day_resid(d, h, tr, base)
    return base + b, coef, b, tr, d


def trees_oracle(d, ym, base, tr, h, cols, p, n):
    """Деревья на ln средней цели с base_margin = опора: (прогноз всех строк, прогноз обучающих строк) — без поправки."""
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=ym[tr], base_margin=base[tr], missing=np.nan), n)
    return bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))


def test_zero_cell_equals_independent_support_plus_mean_residual(gains):
    df = panel19()
    out, meta, res = C.zero_cell(df, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    yh, coef, b, tr, d = oracle_zero(df, "BBB", 5, 2018)
    te = ((d["date"] >= T12.jan(2018)) & (d["date"] < T12.jan(2019))).to_numpy()
    np.testing.assert_allclose(out["yhat"], yh[te], atol=1e-9)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["bias_final"] == pytest.approx(b, abs=1e-9) and abs(b) > 1e-3  # поправка заметна: тест не пуст
    # цель метрики — RV одного дня t+h (столбец y_h), НЕ среднее
    np.testing.assert_allclose(out["rv"], d["y5"].to_numpy(float)[te])
    assert not np.allclose(out["rv"], d["mean"].to_numpy(float)[te])
    np.testing.assert_allclose(out["y"], np.log(out["rv"] + EPS))
    # s²-обуч — дисперсия остатков ln RV_{t+h} − ŷ* обучающей части (ddof = 1)
    rv_tr = d["y5"].to_numpy(float)[tr]
    assert out["s2_tr"].iloc[0] == pytest.approx(np.var((np.log(rv_tr + EPS) - yh[tr])[rv_tr > 0], ddof=1), rel=1e-9)
    assert len(res) == meta["n_val"] and meta["target"] == "mean_rv"


def test_zero_cell_validation_model_uses_tune_train_support_and_residual(gains):
    df = panel19()
    _, meta, res = C.zero_cell(df, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    yh, coef, b, tr, d = oracle_zero(df, "BBB", 5, 2017)  # модель настройки якоря 2018 = итоговая модель якоря 2017
    assert meta["bias_tune"] == pytest.approx(b, abs=1e-9) and np.allclose(meta["har_tune"], coef, atol=1e-8)
    va = ((d["date"] >= T12.jan(2017)) & (d["date"] < T12.jan(2018)) & (d["tp5"] < T12.jan(2018))).to_numpy()
    np.testing.assert_allclose(res["yhat"], yh[va], atol=1e-9)


def test_tune_cell_equals_independent_oracle(gains):
    df = panel19()
    out, meta, res = C.tune_cell(df, "T20c_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    d, ym = rows_of(df, "BBB", 5)
    p, n, cols = H.GRID[meta["point"]], meta["n_estimators"], meta["cols"]
    for gran, b_key, got in ((2018, "bias_final", out["yhat"]), (2017, "bias_tune", None)):
        tr = masks(d, 5, gran) & np.isfinite(ym)
        base, *_ = base_gp(d, np.where(np.isfinite(ym), ym, 0.0), tr)
        raw = trees_oracle(d, ym, base, tr, 5, cols, p, n)
        b = day_resid(d, 5, tr, raw)  # остаток обучающих строк: прогноз деревьев в выборке
        assert meta[b_key] == pytest.approx(b, abs=1e-5)
        if got is not None:
            te = ((d["date"] >= T12.jan(2018)) & (d["date"] < T12.jan(2019))).to_numpy()
            np.testing.assert_allclose(got, (raw + b)[te], atol=1e-5)
    assert len(res) == meta["n_val"] and np.isfinite(meta["qlike_val"]).all()


def test_tune_cell_selects_by_qlike_of_corrected_forecast(gains):
    """Лучшая точка кривой совпадает с qlike_val_best; кривая считается по ŷ* (с поправкой), а не по ŷ: смена поправки меняет кривую."""
    df = panel19()
    _, meta, _ = C.tune_cell(df, "T20c_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    assert min(q for _, _, q in meta["qlike_val"]) == pytest.approx(meta["qlike_val_best"])
    assert meta["bias_tune"] != 0.0


def test_future_after_anchor_does_not_change_model(gains):
    """Будущее не влияет: замена цен/RV строк с датой t в году прогноза и позже не меняет ни опору, ни поправки, ни s² обучения (обучающие строки — tp_h раньше года)."""
    df = panel19()
    after = df["date"] >= T12.jan(2018)
    df2 = df.copy()
    for col in ("y1", "y5", "y22", "rv"):
        df2.loc[after, col] = df2.loc[after, col] * 7.0 + 1.0
    runs = (lambda p: C.zero_cell(p, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, gains)[1],
            lambda p: C.tune_cell(p, "T20c_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, gains)[1])
    for run in runs:
        a, b = run(df), run(df2)
        for k in ("har_final", "har_tune", "bias_final", "bias_tune", "s2_tr", "s2_val", "fallback_final", "floor_final", "v0_bounds_final"):
            assert a[k] == b[k], k
    assert not np.allclose(df.loc[after, "y5"], df2.loc[after, "y5"])


def test_training_row_needs_all_h_days_before_forecast_year(gains):
    """Строка с датой t+h в году прогноза в обучение не входит: n_train_final = число строк с tp_h < 01.01.Y, у которых определена средняя цель."""
    T14.write_gains(gains, 22, [2017])
    df = panel19()
    _, meta, _ = C.zero_cell(df, "T20c_0", "BBB", 22, 2018, T12.COLS, 1, gains)
    d, ym = rows_of(df, "BBB", 22)
    assert meta["n_train_final"] == int(((d["tp22"] < T12.jan(2018)).to_numpy() & np.isfinite(ym)).sum())
    last_t = d.loc[d["tp22"] < T12.jan(2018), "date"].max()
    assert last_t < T12.jan(2018) - pd.Timedelta(days=20)  # последняя обучающая дата t — минимум за h дней до года


def test_rows_without_mean_target_are_excluded_and_counted(gains):
    def post(d):
        d.loc[(d["ticker"] == "BBB") & (d["date"] == pd.Timestamp("2016-06-15")), "y1"] = np.nan  # дыра: строки 4 дней до неё без средней цели (h = 5)
        return d
    df = panel19(post)
    _, meta, _ = C.zero_cell(df, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    d, ym = rows_of(df, "BBB", 5)
    tr = masks(d, 5, 2018)
    assert meta["n_no_target_final"] == int((tr & ~np.isfinite(ym)).sum()) == 5
    assert meta["n_train_final"] == int((tr & np.isfinite(ym)).sum())


def test_anchor_2017_takes_all_own_columns_and_is_finite(gains):
    out, meta, _ = C.tune_cell(panel19(), "T20c_5", "BBB", 5, 2017, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    assert meta["n_features"] == 9 and np.isfinite(out["yhat"]).all() and np.isfinite(meta["bias_final"])


def test_multi_stage_picks_common_point_from_its_own_source_curves(gains):
    for y, q in ((2017, K.const_q(1.0, 5.0)), (2018, K.const_q(3.0, 2.0))):  # среднее по годам: точка 0 — 2,0; точка 1 — 3,5
        K.write_source(gains, "T20c_5", 5, y, q)
    out, meta, res = C.run_stage_cell(panel19(), "T12_20c", "BBB", 5, 2018, T12.COLS, H.GRID, 1, gains, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, "T20c_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    assert meta["common"] and len(out) == meta["n_test"] and len(res) == meta["n_val"] and meta["bias_final"] != 0.0
