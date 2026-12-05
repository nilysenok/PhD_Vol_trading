"""xgbtik st20 (лист Л6): Т20в — известные ответы и мутации.

Известный ответ: при пуле из одной бумаги Т20в совпадает с st14 (`T18gp12_5` / `T12_18gp12`) побитно — кривая, прогноз, s²-обуч, s²-вал, остатки — при ω = 1 и ω = 0,1 (вес своей бумаги 1).
Веса: 1 у строк своей бумаги, ω у остальных; base_margin строки — опора ЕЁ бумаги (чужая опора на тех же строках другая). Сдвиг входа: чужие строки с целью позже границы модели
(валидационный год у модели настройки, прогнозный — у итоговой) не меняют ни кривую, ни прогноз; строки до границы меняют (контроль). Мутанты (копия пакета): чужое будущее в обучении;
перепутанные веса — оба пойманы.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import st14_cell as C14, st14_stages, st20_cell as C, st20_stages as S, store
from models_v2.gl3v.xgbtik.st12_har import components

POINT = H.GRID[0]
KEEP = ["ticker", "date", "tp1", "tp5", "tp22"]


@pytest.fixture
def cells(tmp_path):
    root = tmp_path / "cells"
    T.write_gains(root, 5, [2017])
    return root


def cs_of(df, tickers, cells, year=2018):
    return C.setup_all(df, components(df), 5, year, T12.COLS, tickers, cells)


def write_curves(root, stage, years, q=1.0):
    """Источник общего выбора: кривые 17 бумаг по одной точке (пять n теста), лучший n = 4 (потеря q·(n=2: 2, n=4: 1))."""
    for y in years:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, 5, y, root)
            pq.parent.mkdir(parents=True, exist_ok=True)
            pq.write_bytes(b"")
            js.write_text(json.dumps({"stage": stage, "ticker": t, "h": 5, "year": y, "point": 0, "params": POINT, "n_val": 100, "key": "k",
                                      "qlike_val": [[0, 2, 2 * q], [0, 4, q]]}))


def mutated(df, ticker, mask, k=7.3):
    d = df.copy()
    for c in d.columns.difference(KEEP):
        d.loc[(d["ticker"] == ticker) & mask(d), c] = d.loc[(d["ticker"] == ticker) & mask(d), c] * k + 1.0
    return d


@pytest.mark.parametrize("stage", ["T20v100_5", "T20v10_5"])
def test_single_ticker_tune_equals_st14_bitwise(registered, cells, stage):
    df = T.spike_panel()
    got = C.tune_group(cs_of(df, ["BBB"], cells), stage, 5, 2018, POINT, ["BBB"], 1, H.TEST_NS, True)["BBB"]
    want = C14.tune_cell(df, "T18gp12_5", "BBB", 5, 2018, T12.COLS, [POINT], 1, H.TEST_NS, cells)
    assert got[1]["qlike_val"] == want[1]["qlike_val"] and got[1]["n_estimators"] == want[1]["n_estimators"] and got[1]["point"] == 0
    assert np.array_equal(got[0]["yhat"].to_numpy(), want[0]["yhat"].to_numpy()) and got[1]["s2_tr"] == want[1]["s2_tr"] and got[1]["s2_val"] == want[1]["s2_val"]
    assert got[1]["omega"] == S.ST20[stage]["omega"] and np.array_equal(got[2]["yhat"].to_numpy(), want[2]["yhat"].to_numpy())
    assert got[1]["har_tune"] == want[1]["har_tune"] and got[1]["har_final"] == want[1]["har_final"] and got[1]["v0_bounds_final"] == want[1]["v0_bounds_final"]


@pytest.mark.parametrize("stage", ["T12_20v100", "T12_20v10"])
def test_single_ticker_final_equals_st14_bitwise(registered, cells, stage):
    df = T.spike_panel()
    write_curves(cells, S.ST20[stage]["source"], [2017, 2018])
    got = C.final_group(cs_of(df, ["BBB"], cells), stage, 5, 2018, [POINT], ["BBB"], 1, cells, True)["BBB"]
    want = C14.final_cell(df, "T12_18gp12", "BBB", 5, 2018, T12.COLS, [POINT], 0, 4, 1, True, cells)
    assert got[1]["n_estimators"] == 4 and got[1]["common"] and got[1]["anchors"] == [2017, 2018]  # общий выбор: n = 4 по кривым двух якорей
    assert np.array_equal(got[0]["yhat"].to_numpy(), want[0]["yhat"].to_numpy()) and got[1]["s2_tr"] == want[1]["s2_tr"] and got[1]["s2_val"] == want[1]["s2_val"]
    assert np.array_equal(got[2]["yhat"].to_numpy(), want[2]["yhat"].to_numpy())


def test_setup_all_equals_st14_setup(registered, cells):
    df = T.spike_panel()
    mine = cs_of(df, ["AAA", "BBB"], cells)["BBB"]
    ref = C14._setup(df, "T18gp12_5", "BBB", 5, 2018, T12.COLS, cells)
    assert mine.cols == ref.cols and all(np.array_equal(getattr(mine, k), getattr(ref, k)) for k in ("tr", "va", "fin", "te", "rv", "y")) and mine.bd == ref.bd
    for m in ("va", "te", "fin"):
        assert np.array_equal(mine.btr[0](getattr(mine, m)), ref.btr[0](getattr(ref, m))) and np.array_equal(mine.bfin[0](getattr(mine, m)), ref.bfin[0](getattr(ref, m)))


def check_weights(C_):
    """Пул двух бумаг: строки — маски окон каждой бумаги, base_margin — опора своей бумаги, вес — 1 своим и ω чужим."""
    df = T.spike_panel()
    cs = C_.setup_all(df, components(df), 5, 2018, T12.COLS, ["AAA", "BBB"], CELLS[0])
    for which, ms, bs in (("tr", "tr", "btr"), ("fin", "fin", "bfin")):
        P = C_.pool(cs, which)
        for k, t in enumerate(cs):
            c, rows = cs[t], P.owner == k
            assert int(rows.sum()) == int(getattr(c, ms).sum())  # строки бумаги — ровно её окно
            assert np.array_equal(P.bm[rows], getattr(c, bs)[0](getattr(c, ms))) and np.array_equal(P.y[rows], c.y[getattr(c, ms)])
            w = C_.weights(P, k, 0.1)
            assert (w[rows] == 1.0).all() and (w[~rows] == 0.1).all() and (C_.weights(P, k, 1.0) == 1.0).all()
        other = cs["AAA"].bfin[0](cs["BBB"].fin) if which == "fin" else cs["AAA"].btr[0](cs["BBB"].tr)
        assert not np.allclose(other, P.bm[P.owner == 1])  # чужая опора на тех же строках другая: проверка не пуста


CELLS = [None]


def test_pool_rows_weights_and_own_support(registered, cells):
    CELLS[0] = cells
    check_weights(C)


def curve_and_fit(C_, df, cells, year=2018, ticker="BBB", st="T20v10_5"):
    cs = C_.setup_all(df, components(df), 5, year, T12.COLS, ["AAA", "BBB"], cells)
    r = C_.tune_group(cs, st, 5, year, POINT, [ticker], 1, H.TEST_NS, True)[ticker]
    return r[1]["qlike_val"], r[0]["yhat"].to_numpy()


@pytest.mark.parametrize("stage", ["T20v10_5", "T20v100_5"])
def test_foreign_rows_after_model_boundary_do_not_change_curve_or_forecast(registered, cells, stage):
    df = T.spike_panel()
    jan = lambda y: pd.Timestamp(y, 1, 1)  # noqa: E731
    base_q, base_y = curve_and_fit(C, df, cells, st=stage)
    # настройка: чужие строки с целью с 1.01.2017 (валидационный год якоря 2018) и позже — не в обучении настройки → кривая не меняется
    q1, _ = curve_and_fit(C, mutated(df, "AAA", lambda d: d["tp5"] >= jan(2017)), cells, st=stage)
    assert q1 == base_q
    # итог: чужие строки с целью с 1.01.2018 и позже не в обучении итоговой модели → прогноз года 2018 не меняется
    _, y1 = curve_and_fit(C, mutated(df, "AAA", lambda d: d["tp5"] >= jan(2018)), cells, st=stage)
    assert np.array_equal(y1, base_y)
    # контроль: чужие строки ДО границы в обучении есть — иначе проверка пуста
    q2, y2 = curve_and_fit(C, mutated(df, "AAA", lambda d: d["tp5"] < jan(2016)), cells, st=stage)
    assert q2 != base_q and not np.array_equal(y2, base_y)


def test_forecast_does_not_see_own_or_foreign_data_after_year(registered, cells):
    df = T.spike_panel()
    late = lambda d: d["date"] >= pd.Timestamp("2019-01-01")  # noqa: E731
    write_curves(cells, "T20v100_5", [2017, 2018])
    write_curves(cells, "T20v10_5", [2017, 2018])
    for st in ("T12_20v100", "T12_20v10"):
        a = C.final_group(cs_of(df, ["AAA", "BBB"], cells), st, 5, 2018, [POINT], ["BBB"], 1, cells, True)["BBB"]
        for who in ("AAA", "BBB"):
            b = C.final_group(cs_of(mutated(df, who, late), ["AAA", "BBB"], cells), st, 5, 2018, [POINT], ["BBB"], 1, cells, True)["BBB"]
            assert np.array_equal(a[0]["yhat"].to_numpy(), b[0]["yhat"].to_numpy()) and a[1]["s2_tr"] == b[1]["s2_tr"], f"{st}: {who} после года якоря влияет на прогноз"


def test_omega_is_used_models_differ_between_omegas_and_omega_1_is_one_model(registered, cells):
    df = T.spike_panel()
    cs = cs_of(df, ["AAA", "BBB"], cells)
    P = C.pool(cs, "tr")
    order = list(cs)
    m1 = C.boosters(P, order, 1.0, POINT, {"AAA": 4, "BBB": 4}, 1)
    m01 = C.boosters(P, order, 0.1, POINT, {"AAA": 4, "BBB": 4}, 1)
    assert m1["AAA"] is m1["BBB"] and m01["AAA"] is not m01["BBB"]  # ω = 1 — одна модель на обе бумаги, ω = 0,1 — по модели на бумагу
    d = C.xgb.DMatrix(cs["BBB"].df.loc[cs["BBB"].va, cs["BBB"].cols].to_numpy(np.float32), base_margin=cs["BBB"].btr[0](cs["BBB"].va), missing=np.nan)
    assert not np.allclose(m01["BBB"].predict(d), m1["BBB"].predict(d)) and not np.allclose(m01["AAA"].predict(d), m01["BBB"].predict(d))


def test_run_group_dispatch_and_meta_fields(registered, cells):
    df = T.spike_panel()
    write_curves(cells, "T20v10_5", [2017, 2018])
    t5 = [POINT] * 33  # точка 32 — единственная, что читается
    res = C.run_group(cs_of(df, ["AAA", "BBB"], cells), "T12_20v10", 5, 2018, t5, ["AAA", "BBB"], 1, cells, True)
    assert set(res) == {"AAA", "BBB"}
    for t, (rows, meta, ost) in res.items():
        assert set(rows["ticker"]) == {t} and meta["omega"] == 0.1 and meta["setka_point"] == 32 and meta["n_pool_tickers"] == 2 and meta["ticker"] == t
        assert meta["n_pool_tune"] > meta["n_own_tune"] > 0 and meta["n_pool_final"] > meta["n_own_final"] > 0 and meta["source"] == "T20v10_5" and set(ost["ticker"]) == {t}


def test_mutant_foreign_future_rows_in_training_is_caught(registered, cells, tmp_path):
    df = T.spike_panel()
    jan17 = lambda d: d["tp5"] >= pd.Timestamp(2017, 1, 1)  # noqa: E731
    q_ok = curve_and_fit(C, df, cells)[0]
    assert curve_and_fit(C, mutated(df, "AAA", jan17), cells)[0] == q_ok  # исходный код: чужое будущее не влияет
    pkg = H.mutant(tmp_path, "st20_cell.py", "(c.tr, c.btr[0]) if which == \"tr\" else (c.fin, c.bfin[0])", "(c.fin, c.bfin[0])")  # настройка берёт строки итоговой модели (с валидационным годом)
    H.mod(pkg, "st14_stages").K_SEL = 3
    Cm = H.mod(pkg, "st20_cell")
    assert curve_and_fit(Cm, mutated(df, "AAA", jan17), cells)[0] != curve_and_fit(Cm, df, cells)[0]  # мутант пойман: чужие строки валидационного года меняют кривую


def test_mutant_swapped_weights_is_caught(registered, cells, tmp_path):
    CELLS[0] = cells
    check_weights(C)
    pkg = H.mutant(tmp_path, "st20_cell.py", "np.where(P.owner == own, 1.0, omega)", "np.where(P.owner == own, omega, 1.0)")
    H.mod(pkg, "st14_stages").K_SEL = 3
    with pytest.raises(AssertionError):
        check_weights(H.mod(pkg, "st20_cell"))
