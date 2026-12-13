"""W12-CL, `wcl_walk` на синтетике: месячная переоценка = своя запись (HARQ-J — нормальные уравнения; RG — свой фильтр и квадратура), PIT через боевой `walk`
(порча сессий > d* и целей t⁺ > D не меняет прогнозы дней ≤ d*; пул «закрыто + 1» отказан), fallback и раскрытие экстремумов, цель = rv rck. Seeds 83020, 83050–83052."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_s = importlib.util.spec_from_file_location("wcl_h", Path(__file__).with_name("test_s18_wcl_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
W = H.RW


def test_harq_month_equals_own_numpy_record():
    H.inv_harq_month(W)


def test_rg_month_equals_own_filter_and_quadrature():
    H.inv_rg_month(W)


def test_harq_pit_future_sessions_do_not_change_past_forecasts():
    H.inv_pit(W, "harq")


@pytest.mark.parametrize("var", ["harq", "rg"])
def test_pit_closed_plus_one_refused_by_guard(var):
    H.inv_lead_guard(W, var)


def test_rg_pit_future_sessions_do_not_change_past_forecasts():
    H.inv_pit(W, "rg")


def test_pit_targets_after_D_not_in_pool_walk_output_rows_are_exactly_frame():
    day, fr = H.joint(83050)
    for var in W.VARS:
        df = W.walk(day, fr, var)
        for k in ("d", "t_plus", "rv", "F_fb"):
            src = fr["F" if k == "F_fb" else k].to_numpy()
            assert df[k].to_numpy().tobytes() == src.tobytes()
        ms = H.months(W, fr)
        for a, b in ms[::10]:                                   # пул месяца — сессии ≤ D: число равно числу сессий ≤ D (RG) / парам (HARQ) и не растёт внутри месяца
            assert (df["n_pool"].iloc[a:b] == df["n_pool"].iloc[a]).all()
            assert df["n_pool"].iloc[a] <= int((day["date"] <= np.datetime64(fr["d"].iloc[a])).sum())


def test_pit_pool_grows_month_to_month_only_by_closed_sessions():
    day, fr = H.joint(83050)
    df = W.walk(day, fr, "rg")
    ms = H.months(W, fr)
    for (a, b), (a2, b2) in zip(ms[40:60], ms[41:61]):
        assert df["n_pool"].iloc[a2] - df["n_pool"].iloc[a] == int(((day["date"] > np.datetime64(fr["d"].iloc[a])) & (day["date"] <= np.datetime64(fr["d"].iloc[a2]))).sum())


@pytest.mark.parametrize("var", ["harq", "rg"])
def test_fallback_nonnumeric_extreme_n_min_and_early_dates(var):
    H.inv_fallback(W, var)


def test_inputs_rv_equality_is_bitwise_and_detects_wrong_alignment():
    H.inv_inputs(W)


def test_day_of_bars_known_answer_rv_rq_roc():
    H.inv_bars(W)


def test_unknown_variant_refused():
    day, fr = H.joint(83050)
    with pytest.raises(SystemExit):
        W.walk(day, fr, "garch")
