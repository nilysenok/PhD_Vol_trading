"""xgbtik st17 (лист Л3 круга 7): Т20г (gamma), Т20м (монотонность), Т20мс (ансамбль) — известные ответы и мутации.

Независимый пересчёт — `T.oracle14` (опора, границы, пол, МНК + xgboost напрямую) и прямой вызов xgboost с теми же параметрами. Известные ответы: gamma = 0 даёт прежний st14 (кривая и прогноз побитно);
огромная gamma (1e9) не пускает ни одного разбиения — прогноз = опора; monotone_constraints +1 даёт неубывающую поправку (на игрушке с убывающей истиной); готовая кривая gamma = 0 действительно
переиспользуется; прогноз года Y не зависит от строк с датой после Y и от целей строк года Y; ансамбль — полусумма ŷ (для форм, линейных по s², это среднее двух ln F).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T
import xgboost as xgb
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, st6_ostatki as O, st14_cell as C14, st17_cell as C, st17_stages as S, store

SEL = ["rv_w", "jump", "rv", "w0", "m0"]  # отбор по GAIN при K_SEL = 3 (см. test_gl3v_xgbtik_st14_cell)
MONO = "(1,0,1,1,1)"  # rv_w, rv, w0, m0 — уровень; jump — нет
CAUGHT = (AssertionError, ValueError, KeyError)


@pytest.fixture
def cells(tmp_path):
    root = tmp_path / "cells"
    T.write_gains(root, 5, [2017])
    return root


def grid2(g1: float = 50.0) -> list:
    """Две точки H.GRID × gamma {0; g1}: номер = 2·точка + номер gamma."""
    return S.combos(H.GRID, (0, 1), (0.0, g1))


def oracle_yhat(df, p: dict, n: int, mono: str | None) -> pd.Series:
    """Прогноз итоговой модели якоря 2018 (бумага BBB, h5, gp12-входы SEL): опора из `oracle14`, деревья xgboost напрямую с gamma из p и monotone_constraints."""
    pred, d, _, _, _, base, _ = T.oracle14(df, "BBB", 5, 2018, SEL, p, n, "gp")
    y, tr = np.log(d["y5"].to_numpy() + consts.EPS), (d["tp5"] < T12.jan(2018)).to_numpy()
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1, **({"monotone_constraints": mono} if mono else {})}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, SEL].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    return pd.Series(bst.predict(xgb.DMatrix(d[SEL].to_numpy(np.float32), base_margin=base, missing=np.nan)), index=d["date"]), pd.Series(base, index=d["date"])


def final(df, stage, p, n, cells, pt=0, grid=None):
    return C.final_cell(df, stage, "BBB", 5, 2018, T12.COLS, grid or [p], pt, n, 1, True, cells)


@pytest.mark.parametrize("gamma", [0.0, 3.0])
def test_final_cell_gamma_matches_independent_xgboost(registered, cells, gamma):
    df, p = T.spike_panel(), {**H.GRID[0], "gamma": gamma}
    out, meta, _ = final(df, "T12_20g", p, 4, cells)
    want, _ = oracle_yhat(df, p, 4, None)
    assert np.allclose(out["yhat"], T12.pick(want, out["date"]), atol=1e-5) and meta["gamma"] == gamma and meta["monotone"] is None


def test_huge_gamma_means_no_splits_forecast_equals_support_and_gamma_is_used(registered, cells):
    df = T.spike_panel()
    out0, _, _ = final(df, "T12_20g", {**H.GRID[0], "gamma": 0.0}, 4, cells)
    outg, _, _ = final(df, "T12_20g", {**H.GRID[0], "gamma": 1e9}, 4, cells)
    _, base = oracle_yhat(df, {**H.GRID[0], "gamma": 1e9}, 4, None)
    shift = outg["yhat"].to_numpy(float) - T12.pick(base, outg["date"])
    assert np.ptp(shift) < 1e-5  # ни одного разбиения: от опоры остаётся лишь общий сдвиг листьев-корней (один на все строки)
    assert np.ptp(out0["yhat"].to_numpy(float) - T12.pick(base, out0["date"])) > 1e-2  # при gamma = 0 деревья различают строки; «gamma не доходит до xgboost» ловится


def test_gamma_zero_equals_st14_final_bitwise(registered, cells):
    df, p = T.spike_panel(), {**H.GRID[0], "gamma": 0.0}
    a = final(df, "T12_20g", p, 4, cells)
    b = C14.final_cell(df, "T18gp12_5", "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
    assert np.array_equal(a[0]["yhat"].to_numpy(), b[0]["yhat"].to_numpy()) and a[1]["s2_tr"] == b[1]["s2_tr"] and a[1]["s2_val"] == b[1]["s2_val"]


def test_monotone_toy_known_answer_and_constraint_is_what_makes_it_hold():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 600)
    d = xgb.DMatrix(x[:, None].astype(np.float32), label=-x + rng.normal(0, 0.05, 600), base_margin=np.zeros(600))
    grid = xgb.DMatrix(np.linspace(-1, 1, 50, dtype=np.float32)[:, None], base_margin=np.zeros(50))
    p = {**H.GRID[0], "max_depth": 3, "min_child_weight": 1.0}
    free = np.diff(C._train(p, d, 30, 1).predict(grid))
    up = np.diff(C._train(p, d, 30, 1, (1,)).predict(grid))
    assert (free < -1e-6).any() and (up >= -1e-12).all()  # без ограничения истина убывает; с +1 — неубывающая (в итоге плоская)


def test_cell_monotone_vector_and_forecast_match_xgboost_with_constraints(registered, cells):
    df, p = T.spike_panel(), {**H.GRID[0], "gamma": 0.0}
    out, meta, _ = final(df, "T12_20m", p, 4, cells)
    assert meta["monotone"] == [1, 0, 1, 1, 1] and meta["cols"] == SEL
    want, _ = oracle_yhat(df, p, 4, MONO)
    assert np.allclose(out["yhat"], T12.pick(want, out["date"]), atol=1e-5)
    free, _ = oracle_yhat(df, p, 4, None)
    assert not np.allclose(T12.pick(free, out["date"]), out["yhat"], atol=1e-6)  # ограничение действует (иначе тест пуст)
    t = C.tune_cell(df, "T20m_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, None, cells)
    assert t[1]["monotone"] == [1, 0, 1, 1, 1] and "gamma0_reused" in t[1] and not t[1]["gamma0_reused"]


def test_tune_gamma0_curve_equals_st14_curve_and_reuse_is_wired(registered, cells):
    df, cmb = T.spike_panel(), grid2()
    ref = C14.tune_cell(df, "T18gp12_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, cells)[1]["qlike_val"]
    curve0 = {(int(i), int(n)): q for i, n, q in ref}
    full = C.tune_cell(df, "T20g_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, None, cells, cmb)  # gamma = 0 обучается заново
    for i, n, q in full[1]["qlike_val"]:
        if cmb[i][0]["gamma"] == 0.0:
            assert q == curve0[(cmb[i][1], n)]  # независимый путь (st14) даёт ту же кривую побитно
    reuse = C.tune_cell(df, "T20g_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, curve0, cells, cmb)
    assert reuse[1]["qlike_val"] == full[1]["qlike_val"] and reuse[1]["point"] == full[1]["point"] and reuse[1]["gamma0_reused"]
    assert np.array_equal(reuse[0]["yhat"].to_numpy(), full[0]["yhat"].to_numpy())
    fake = {**curve0, (1, 4): 1e-9}  # подложенная готовая кривая: ячейка обязана её прочитать (точка 1, gamma 0 → номер 2)
    f = C.tune_cell(df, "T20g_5", "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS, fake, cells, cmb)[1]
    assert (f["point"], f["n_estimators"], f["params"]["gamma"]) == (2, 4, 0.0) and f["qlike_val_best"] == 1e-9


def test_forecast_of_year_does_not_see_later_rows_or_own_targets(registered, cells):
    df = T.spike_panel()
    late = df["date"] >= pd.Timestamp("2019-01-01")
    own = (df["date"] >= pd.Timestamp("2018-01-01")) & ~late
    for c in df.columns.difference(["ticker", "date", "tp1", "tp5", "tp22"]):
        df2 = df.copy()
        df2.loc[late, c] = df2.loc[late, c] * 7.3 + 1.0
        for st, p in (("T12_20g", {**H.GRID[0], "gamma": 2.0}), ("T12_20m", H.GRID[1])):
            a, b = final(df, st, p, 4, cells), final(df2, st, p, 4, cells)
            assert np.array_equal(a[0]["yhat"].to_numpy(), b[0]["yhat"].to_numpy()), f"{st}: столбец {c} после года якоря влияет на прогноз"
    df3 = df.copy()
    df3.loc[own, "y5"] = df3.loc[own, "y5"] * 9.0
    a, b = final(df, "T12_20g", H.GRID[0], 4, cells), final(df3, "T12_20g", H.GRID[0], 4, cells)
    assert np.array_equal(a[0]["yhat"].to_numpy(), b[0]["yhat"].to_numpy()) and a[1]["s2_tr"] == b[1]["s2_tr"]


def write_pair(root, stage, ticker, yh, s2t, s2v, rv=(1.0, 2.0, 4.0)):
    dates = pd.to_datetime(["2018-01-03", "2018-01-04", "2018-01-05"])
    rows = pd.DataFrame({"ticker": ticker, "date": dates, "tdate": dates + pd.Timedelta(days=5), "rv": rv, "y": np.log(rv), "yhat": yh, "s2_tr": s2t, "s2_val": s2v})
    store.save(rows, {"stage": stage, "ticker": ticker, "h": 22, "year": 2018}, "k", root)
    res = rows[["ticker", "date", "tdate", "rv", "y", "yhat"]].iloc[:2].assign(yhat=np.array(yh)[:2] + 0.1)
    pq, _ = O.paths(stage, ticker, 22, 2018, root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(pq, index=False)
    return rows, res


def test_ms_cell_is_half_sum_and_equals_geometric_mean_of_linear_forms(tmp_path):
    ra, _ = write_pair(tmp_path, "PA", "AAA", [0.0, 1.0, 2.0], 0.2, 0.6)
    rb, _ = write_pair(tmp_path, "PB", "AAA", [1.0, 1.0, 0.0], 0.4, 0.2)
    out, meta, res = C.ms_cell("T12_20ms", "AAA", 22, 2018, tmp_path, ("PA", "PB"))
    assert np.allclose(out["yhat"], [0.5, 1.0, 1.0]) and meta["s2_tr"] == pytest.approx(0.3) and meta["s2_val"] == pytest.approx(0.4) and len(out) == 3
    assert np.allclose(res["yhat"], [0.6, 1.1]) and list(res.columns) == ["ticker", "date", "tdate", "rv", "y", "yhat"]
    for c, col in ((0.0, None), (0.30, "s2_tr"), (0.50, "s2_val")):  # exp, Т2с30, Т2б (c·s² с s² соответствующей ячейки)
        f = lambda r: np.exp(r["yhat"] + (c * r[col] if col else 0.0))  # noqa: E731
        assert np.allclose(np.exp(out["yhat"] + (c * out[col] if col else 0.0)), np.sqrt(f(ra) * f(rb)))


@pytest.mark.parametrize("bad", ["rows", "target"])
def test_ms_cell_refuses_misaligned_inputs(tmp_path, bad):
    write_pair(tmp_path, "PA", "AAA", [0.0, 1.0, 2.0], 0.2, 0.6)
    write_pair(tmp_path, "PB", "AAA", [1.0, 1.0, 0.0], 0.4, 0.2, rv=(1.0, 2.0, 4.0) if bad == "rows" else (1.0, 2.0, 5.0))
    if bad == "rows":
        pq, js = store.paths("PB", "AAA", 22, 2018, tmp_path)
        pd.read_parquet(pq).iloc[:2].to_parquet(pq, index=False)
    with pytest.raises(CAUGHT):
        C.ms_cell("T12_20ms", "AAA", 22, 2018, tmp_path, ("PA", "PB"))


def write_curves(root, stage, year, qs):
    """Источник Т20г: 17 бумаг, четыре сочетания (2 точки × gamma {0; 50}); qs — потеря по номеру сочетания (одна на все n)."""
    cmb = grid2()
    for t in data.TICKERS:
        pq, js = store.paths(stage, t, 5, year, root)
        pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        pt = int(np.argmin(qs))
        js.write_text(json.dumps({"stage": stage, "ticker": t, "h": 5, "year": year, "point": pt, "params": cmb[pt][0], "n_val": 100, "key": f"{stage}{year}",
                                  "qlike_val": [[i, n, qs[i]] for i in range(4) for n in H.TEST_NS]}))


def test_multi_g_picks_common_combo_over_all_past_anchors(registered, cells, monkeypatch):
    monkeypatch.setattr(S, "POINTS", (0, 1))
    monkeypatch.setattr(S, "GAMMAS", (0.0, 50.0))
    write_curves(cells, "T20g_5", 2017, [1.0, 9.0, 9.0, 4.0])
    write_curves(cells, "T20g_5", 2018, [9.0, 9.0, 2.0, 3.0])  # среднее по двум годам: номера 0, 3 → 5,0 и 3,5; номер 2 → 5,5; по одному 2018 году выбран был бы номер 2
    _, meta, _ = C.run_stage_cell(T.spike_panel(), "T12_20g", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)
    assert (meta["point"], meta["gamma"], meta["source"], meta["anchors"]) == (3, 50.0, "T20g_5", [2017, 2018]) and meta["params"] == {**H.GRID[1], "gamma": 50.0}
    assert meta["qlike_val_mean_years"] == pytest.approx(3.5)
