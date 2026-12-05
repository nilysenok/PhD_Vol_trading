"""xgbtik st18 (круг 7, лист Л4): ячейки Т20л (степенная опора, окно 5,5 года) и Т20ок (опора Т18gp12, окно 5,5 года).

Независимый пересчёт `oracle` — явные циклы numpy + МНК + xgboost напрямую, без кода пакета. Панель начинается в 2010 году: у якоря 2018 окно 5,5 года (с 01.07.2012 для итоговой
модели, с 01.07.2011 для настройки) реально отсекает старые строки. Известный ответ для Т20ок: при окне, охватывающем всё обучение (панель с 2014 года), ячейки побитно равны
ячейкам Т18gp / Т18gp12 (окно — единственное отличие).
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

from models_v2.gl3v.xgbtik import consts, st14_cell as C14, st14_stages as S14, st18_cell as C, st18_stages as S

LAM, EPS = 0.625, consts.EPS
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)


def panel18(start="2010-01-04", var="p"):
    """Панель st12-типа с jump_lag1 / jump_lag5 (сдвиг jump по строкам бумаги). Спайки объёма BBB в 2011 (вне окна якоря 2018): границы v0 по обучению и по окну различаются."""
    def post(d):
        for day, v in (("2011-03-15", 500.0), ("2011-04-12", 1e-4)):
            d.loc[(d["ticker"] == "BBB") & (d["date"] == pd.Timestamp(day)), "volume"] = v
        g = d.sort_values(["ticker", "date"]).groupby("ticker")["jump"]
        d["jump_lag1"], d["jump_lag5"] = g.shift(1).reindex(d.index), g.shift(5).reindex(d.index)
        return d
    return T12.spanel(var, start=start, noise=0.05, post=post)


@pytest.fixture
def gains(tmp_path, eight):  # noqa: F811
    """Корень ячеек с total_gain якоря 2017 (нужен якорю 2018); K_SEL = 3 (в миниатюре 7 собственных); возвращает корень."""
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    k = S14.K_SEL
    S14.K_SEL = 3
    yield cells
    S14.K_SEL = k


def rows_of(df, ticker, h):
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in T12.comps12(full["rv"], full["rsv_neg"], full["volume"]).items():
        full[k] = v
    return full[full[f"y{h}"].notna()].reset_index(drop=True)


def base_l(d, h, gran, months=66):
    """Опора Т20л явными циклами: (ln F всех строк, коэффициенты, маска обучения tr, маска окна)."""
    rv = d[f"y{h}"].to_numpy(float)
    tr = (d[f"tp{h}"] < T12.jan(gran)).to_numpy()
    win = tr & (d["date"] >= T12.jan(gran) - pd.DateOffset(months=months)).to_numpy()
    X = d[["d0", "w0", "m0", "jump", "jump_lag1", "jump_lag5"]].to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & (X >= 0).all(axis=1)
    Z = np.column_stack([np.ones(len(d)), np.where(ok[:, None], X, 0.0) ** LAM])
    z, sel = rv ** LAM, win & ok
    coef = np.linalg.lstsq(Z[sel], z[sel], rcond=None)[0]
    raw = np.where(ok, Z @ coef, np.nan)
    out = np.where(np.isfinite(raw) & (raw >= z[sel].min()) & (raw <= z[sel].max()), raw, z[sel].mean())
    return np.log(np.maximum(out ** (1 / LAM), EPS)), coef, tr, win


def base_ok(d, h, gran, months=66):
    """Опора Т20ок явными циклами: пол d0, границы v0 и МНК — только по строкам окна."""
    y = np.log(d[f"y{h}"].to_numpy(float) + EPS)
    tr = (d[f"tp{h}"] < T12.jan(gran)).to_numpy()
    win = tr & (d["date"] >= T12.jan(gran) - pd.DateOffset(months=months)).to_numpy()
    d0 = d["d0"].to_numpy(float)
    floor = float(np.percentile(np.sort(d0[win & np.isfinite(d0)]), 1.0))
    x = np.maximum(d[["d0", "w0", "m0"]].to_numpy(float), floor)
    v0 = np.clip(d["v0"].to_numpy(float), d["v0"].to_numpy()[win].min(), d["v0"].to_numpy()[win].max())
    ok = np.isfinite(x).all(axis=1) & (x > 0).all(axis=1) & np.isfinite(d["sn0"].to_numpy(float))
    X = np.column_stack([np.ones(len(d)), np.log(np.where(ok[:, None], x, 1.0)), np.where(ok, d["sn0"].to_numpy(float), 0.0), v0])
    coef = np.linalg.lstsq(X[win & ok], np.maximum(y, np.log(floor + EPS))[win & ok], rcond=None)[0]
    return np.where(ok, X @ coef, y[win].mean()), coef, tr, win


def trees(d, base, tr, h, cols, p, n):
    """Деревья на ln(RV + EPS) с base_margin = опора; прогноз всех строк."""
    y = np.log(d[f"y{h}"].to_numpy(float) + EPS)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    return pd.Series(bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan)), index=d["date"])


ORACLE = {"l": base_l, "ok": base_ok}


def zero_differs(cm, var, df, root, ticker="BBB", h=5, year=2018, **kw) -> bool:
    """Справка T20x_0 расходится с независимым пересчётом (прогноз года, коэффициенты итоговой опоры, число строк окна) или ячейка упала."""
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.zero_cell(df, f"T20{var}_0", ticker, h, year, T12.COLS, 1, root)
            d = rows_of(df, ticker, h)
            base, coef, _, win = ORACLE[var](d, h, year, **kw)
        te = ((d["date"] >= T12.jan(year)) & (d["date"] < T12.jan(year + 1))).to_numpy()
        bd = True if var == "l" else np.allclose(meta["v0_bounds_final"], [d["v0"].to_numpy()[win].min(), d["v0"].to_numpy()[win].max()])  # границы v0 — по строкам окна
        return not (np.allclose(out["yhat"], base[te], atol=1e-9) and np.allclose(meta["har_final"], coef, atol=1e-8) and meta["n_window_final"] == int(win.sum()) and bd)
    except CAUGHT:
        return True


def tune_differs(cm, var, df, root, ticker="BBB", h=5, year=2018) -> bool:
    """Ячейка T20x_5 (своя настройка) расходится с независимым пересчётом: прогноз года и коэффициенты опоры итоговой и настроечной моделей."""
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.tune_cell(df, f"T20{var}_5", ticker, h, year, T12.COLS, H.GRID, 1, H.TEST_NS, root)
            d = rows_of(df, ticker, h)
            base, coef, tr, _ = ORACLE[var](d, h, year)
            pred = trees(d, base, tr, h, meta["cols"], H.GRID[meta["point"]], meta["n_estimators"])
            _, coef_t, _, _ = ORACLE[var](d, h, year - 1)
        return not (np.allclose(out["yhat"], T12.pick(pred, out["date"]), atol=1e-5) and np.allclose(meta["har_final"], coef, atol=1e-8)
                    and np.allclose(meta["har_tune"], coef_t, atol=1e-8))
    except CAUGHT:
        return True


@pytest.mark.parametrize("var", ["l", "ok"])
def test_zero_cell_equals_independent_support(var, gains):
    df = panel18()
    assert not zero_differs(C, var, df, gains)
    _, meta, _ = C.zero_cell(df, f"T20{var}_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    d = rows_of(df, "BBB", 5)
    tr = (d["tp5"] < T12.jan(2018)).to_numpy()
    assert 0 < meta["n_window_final"] < int(tr.sum())  # окно реально отсекает старые строки; тест не пуст
    assert meta["window_first_final"] >= "2012-07-01" and meta["window_months"] == 66 and meta["n_features"] == len(meta["cols"]) == 5


@pytest.mark.parametrize("var", ["l", "ok"])
def test_tune_cell_equals_independent_oracle(var, gains):
    assert not tune_differs(C, var, panel18(), gains)


def test_window_changes_the_answer_and_wider_window_is_not_the_same(gains):
    df = panel18()
    assert zero_differs(C, "l", df, gains, months=78) and zero_differs(C, "ok", df, gains, months=78)  # окно 6,5 года — иной ответ
    assert not zero_differs(C, "l", df, gains, months=66)


def test_ok_bez_okna_ravna_t18gp(gains):
    """Окно охватывает всё обучение (панель с 2014 года, якорь 2018) — T20ok_0 = T18gp_0 и T20ok_5 = T18gp12_5 побитно."""
    df = panel18(start="2014-06-09")
    a, ma, ra = C.zero_cell(df, "T20ok_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    b, mb, rb = C14.zero_cell(df, "T18gp_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    assert ma["n_window_final"] == mb["n_train_final"] and ma["n_window_tune"] == mb["n_train_tune"]
    for c in ("yhat", "s2_tr", "s2_val"):
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy())
    np.testing.assert_array_equal(ra["yhat"].to_numpy(), rb["yhat"].to_numpy())
    a, ma, _ = C.tune_cell(df, "T20ok_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    b, mb, _ = C14.tune_cell(df, "T18gp12_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    assert (ma["point"], ma["n_estimators"], ma["cols"]) == (mb["point"], mb["n_estimators"], mb["cols"]) and ma["qlike_val"] == mb["qlike_val"]
    np.testing.assert_array_equal(a["yhat"].to_numpy(), b["yhat"].to_numpy())
    assert ma["har_final"] == mb["har_final"] and ma["floor_final"] == mb["floor_final"] and ma["v0_bounds_final"] == mb["v0_bounds_final"]


def test_l_zero_cell_future_does_not_change_forecast(gains):
    """Будущее не влияет: цели строк года прогноза (дата t в 2018) не входят в опору; их замена не меняет прогноз года."""
    df = panel18()
    after = df["date"] >= T12.jan(2018)
    df2 = df.copy()
    for h in (1, 5, 22):
        df2.loc[after, f"y{h}"] = df2.loc[after, f"y{h}"] * 7.0 + 1.0
    for var in ("l", "ok"):
        a = C.zero_cell(df, f"T20{var}_0", "BBB", 5, 2018, T12.COLS, 1, gains)[0]
        b = C.zero_cell(df2, f"T20{var}_0", "BBB", 5, 2018, T12.COLS, 1, gains)[0]
        np.testing.assert_array_equal(a["yhat"].to_numpy(), b["yhat"].to_numpy())
        assert not np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())  # подмена сработала: тест не пуст


def test_l_meta_counts_replaced_rows_by_filter(gains):
    df = panel18()
    _, meta, _ = C.zero_cell(df, "T20l_0", "BBB", 5, 2018, T12.COLS, 1, gains)
    d = rows_of(df, "BBB", 5)
    te = ((d["date"] >= T12.jan(2018)) & (d["date"] < T12.jan(2019))).to_numpy()
    base, _, _, _ = base_l(d, 5, 2018)
    assert meta["n_repl_test"] >= 0 and meta["n_repl_val"] >= 0 and meta["rank_final"] == 7 and len(base[te]) == meta["n_test"]
    assert meta["n_fit_final"] <= meta["n_window_final"]


def test_anchor_2017_takes_all_own_columns(gains):
    _, meta, _ = C.tune_cell(panel18(), "T20l_5", "BBB", 5, 2017, T12.COLS, H.GRID, 1, H.TEST_NS, gains)
    assert meta["n_features"] == 9 and meta["point"] in (0, 1) and np.isfinite(meta["qlike_val"]).all()  # якорь 2017 — все 7 собственных (в миниатюре) + w0 + m0


@pytest.mark.parametrize("var", ["l", "ok"])
def test_multi_stage_picks_common_point_from_its_own_source_curves(var, gains):
    for y, q in ((2017, K.const_q(1.0, 5.0)), (2018, K.const_q(3.0, 2.0))):  # среднее по годам: точка 0 — 2,0; точка 1 — 3,5 (по одному 2018 году выбрана была бы точка 1)
        K.write_source(gains, f"T20{var}_5", 5, y, q)
    out, meta, res = C.run_stage_cell(panel18(), f"T12_20{var}", "BBB", 5, 2018, T12.COLS, H.GRID, 1, gains, True)
    assert (meta["point"], meta["source"], meta["anchors"]) == (0, f"T20{var}_5", [2017, 2018]) and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    assert meta["common"] and meta["opora"] == var and len(out) == meta["n_test"] and len(res) == meta["n_val"]
