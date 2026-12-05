"""Сравнение XGBoost / HAR-J (`sravn_core`): синтетика с известным ответом, ручной расчёт DM и HAC, отказы, окна, учёт строк."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_sravn_helpers as H

from models_v2.gl3v.xgbtik import sravn_core as C


def test_all_properties_hold():
    bad = [k for k, v in H.props(C).items() if not v]
    assert not bad, bad


def test_qlike_hand_values():
    assert C.qlike(1.0, 1.0) == 0.0
    assert abs(C.qlike(math.e, 1.0) - (math.e - 2.0)) < 1e-15  # r = e
    assert abs(C.qlike(1.0, 2.0) - (0.5 + math.log(2.0) - 1.0)) < 1e-15  # r = 1/2


def test_dm_hand_lag0_lag1_lag2():
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # d̄ = 3, γ0 = 2, γ1 = 0.8, γ2 = −0.2
    assert abs(C.dm_hac(d, 0)["dm"] - 3.0 / math.sqrt(2.0 / 5.0)) < 1e-12
    assert abs(C.dm_hac(d, 1)["lrv"] - (2.0 + 2 * 0.5 * 0.8)) < 1e-12
    assert abs(C.dm_hac(d, 2)["lrv"] - (2.0 + 2 * (2 / 3) * 0.8 + 2 * (1 / 3) * (-0.2))) < 1e-12
    r = C.dm_hac(d, 1)
    assert abs(r["dm"] - 3.0 / math.sqrt(2.8 / 5.0)) < 1e-12 and abs(r["p_two"] - math.erfc(abs(r["dm"]) / math.sqrt(2))) < 1e-15


def test_hac_against_statsmodels():
    sw = pytest.importorskip("statsmodels.stats.sandwich_covariance")
    rng = np.random.default_rng(7)
    x = rng.normal(size=300)
    x = x + 0.4 * np.roll(x, 1)
    xc = (x - x.mean())[:, None]
    for lag in (0, 3, 21):
        assert abs(C.nw_lrv(x, lag) - float(sw.S_hac_simple(xc, nlags=lag)[0, 0]) / len(x)) < 1e-12


def test_dm_known_difference_series():
    """d_t = −0,1 + периодический шум с нулевым средним: среднее известно, знак DM отрицателен (XGBoost лучше), p двусторонний мал."""
    d = np.array([-0.1 + 0.02 * ((-1) ** t) for t in range(200)])
    r = C.dm_hac(d, 5)
    assert abs(r["mean_d"] + 0.1) < 1e-12 and r["dm"] < -10 and r["p_two"] < 1e-12
    assert 0.0 <= C.dm_hac(-d, 5)["p_two"] <= 1.0 and abs(C.dm_hac(-d, 5)["p_two"] - r["p_two"]) < 1e-15  # симметрия: p двусторонний, не зависит от знака


def test_dm_degenerate_series():
    r = C.dm_hac(np.full(10, -0.1), 5)
    assert np.isnan(r["dm"]) and np.isnan(r["p_two"]) and abs(r["mean_d"] + 0.1) < 1e-15


def test_lag_rule():
    assert [C.lag_of(h) for h in (1, 5, 22)] == [5, 5, 21]


def test_holm_hand():
    assert C.holm_family([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    with pytest.raises(C.Refusal):
        C.holm_family([0.01, float("nan"), 0.5])


def test_m17_refuses_not_17_tickers():
    x, hj = H.scenario()
    M = C.merge_pair(x[x["ticker"] != "T16"], hj)
    with pytest.raises(C.Refusal):
        C.evaluate_window(M, "full", 1)


def test_duplicate_keys_refused():
    x, hj = H.scenario()
    with pytest.raises(C.Refusal):
        C.merge_pair(pd.concat([x, x.iloc[:1]]), hj)


def test_facts_mismatch_stops():
    x, hj = H.scenario()
    ok = C.check_facts(C.merge_pair(x, hj))
    assert ok["max_rel"] == 0.0 and ok["n_common"] == len(x) and ok["n_tp_mismatch"] == len(x)  # цели в синтетике различаются нарочно
    x2 = x.copy()
    x2.loc[x2.index[10], "rv"] *= 1 + 1e-6
    with pytest.raises(C.Refusal):
        C.check_facts(C.merge_pair(x2, hj))
    x3 = x.copy()
    x3.loc[x3.index[10], "rv"] *= 1 + 1e-12
    assert C.check_facts(C.merge_pair(x3, hj))["max_rel"] < 1e-9
    x4 = x.copy()
    x4.loc[x4["rv"] == 0.0, "rv"] = 1.0  # знак rv > 0 расходится
    with pytest.raises(C.Refusal):
        C.check_facts(C.merge_pair(x4, hj))


def test_windows_by_forecast_date_and_cuts():
    x, hj = H.scenario()
    M = C.merge_pair(x, hj)
    w19 = M[C.mask(M, "2019")]
    assert set(w19["date"].dt.year) == {2019} and (w19["date"] == pd.Timestamp("2019-12-30")).any()  # цель в 2020, год даты 2019: входит
    assert not (M[C.mask(M, "2019")]["date"] == pd.Timestamp("2018-12-30")).any()  # цель в 2019, год даты 2018: не входит
    dev = M[C.mask(M, "dev")]
    assert dev["date"].dt.year.max() == 2021 and not (dev["date"] == pd.Timestamp("2021-12-30")).any() and (dev["date"] == pd.Timestamp("2021-06-15")).any()
    full = M[C.mask(M, "full")]
    assert not (full["date"] == pd.Timestamp("2025-12-30")).any() and (full["rv_h"] > 0).all()
    assert (full["date"].dt.year == 2022).any() and not (M[C.mask(M, "full_bez2022")]["date"].dt.year == 2022).any()
    nz = M[C.mask(M, "full_bez_zamen")]
    assert len(nz) == len(full) - 1


def test_by_year_and_by_ticker_consistent_with_window():
    x, hj = H.scenario()
    M = C.merge_pair(x, hj)
    y = C.by_year_table(M).set_index("god")
    assert (y["n_tickers"] == 17).all() and y.loc[2019, "m17_x"] == pytest.approx(C.evaluate_window(M, "2019", 1)["m17_x"], abs=1e-15)
    assert y.loc[2019, "razn"] == pytest.approx(y.loc[2019, "m17_x"] - y.loc[2019, "m17_h"])
    t = C.by_ticker_table(M)
    assert t["full_x"].mean() == pytest.approx(C.evaluate_window(M, "full", 1)["m17_x"], abs=1e-15)
    y2 = C.by_year_table(C.merge_pair(x[~((x["ticker"] == "T16") & (x["date"].dt.year == 2018))], hj)).set_index("god")
    assert y2.loc[2018, "n_tickers"] == 16 and np.isnan(y2.loc[2018, "m17_x"]) and not np.isnan(y2.loc[2019, "m17_x"])


def test_accounting_counts():
    x, hj = H.scenario()
    a = C.accounting(x, hj)
    assert a["x"]["n_file"] == len(x) and a["h"]["n_file"] == len(hj)
    assert a["x"]["cel_posle_2025"] == 17 and a["h"]["cel_posle_2025"] == 17  # строки 30.12.2025
    assert a["x"]["rv_ne_polozh"] == 1 and a["h"]["rv_ne_polozh"] == 1 and a["n_repl_h"] == 1
    assert a["n_pair"] == len(x) - 18 and a["x"]["bez_pary"] == 0 and a["h"]["bez_pary"] == 0
    x2 = x.drop(x.index[[0, 1, 2]])  # три строки есть только у HAR-J
    a2 = C.accounting(x2, hj)
    assert a2["h"]["bez_pary"] == 3 and a2["x"]["bez_pary"] == 0 and a2["n_pair"] == a["n_pair"] - 3


def test_compare_end_to_end():
    x, hj = H.scenario()
    r = C.compare(x, hj, 5)
    assert set(r["windows"]) == set(C.WINDOWS) and r["facts"]["n_common"] == len(x)
    ref = H.reference(x, hj, "full", 5)
    w = r["windows"]["full"]
    assert w["n_luchshe"] == ref["n_better"] and w["otnoshenie_pct"] == pytest.approx(100.0 * ref["m17_x"] / ref["m17_h"])
    assert w["razn"] == pytest.approx(ref["m17_x"] - ref["m17_h"]) and w["lag"] == 5 and w["n_tickers"] == 17
