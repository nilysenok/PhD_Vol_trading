"""L3: исполнитель пересчёта S5/S6, подходы A–D, daily.

Вызывает исходный код диссертации (коммит c22a4b3, каталог legacy_c22a4b3/) без правок логики.
Ветка daily из process_ticker_v41 (legacy_c22a4b3/strategies_walkforward_v4_1.py:1145-1226),
только S5 и S6; все параметры, сетки и окна берутся из legacy-модулей.
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
os.environ["NUMBA_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

LEGACY = Path(__file__).resolve().parent / "legacy_c22a4b3"
sys.path.insert(0, str(LEGACY))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import strategies_walkforward_v4_1 as v41  # noqa: E402
import strategies_walkforward_v4 as v4  # noqa: E402
from strategies_walkforward import (  # noqa: E402
    A_TEST_YEARS, BCD_TEST_YEARS, SIGNAL_GRIDS, STRATEGY_NAMES, TICKERS, calc_pivot_daily,
    compute_base, precompute_donchian_cache, precompute_sma_cache, precompute_supertrend_cache,
    precompute_vwap_cache,
)
from strategies_walkforward_v4 import approach_d_v4  # noqa: E402

COLUMNS = ["date", "strategy", "tf", "ticker", "approach", "test_year",
           "position", "daily_gross_return"]
TF = "daily"


def tickers():
    return list(TICKERS)


def _sigma_dict(vpred_df, ticker, bar_dates, n):
    """Выравнивание прогноза на бар: V41:1198-1213 (searchsorted side=right, строка с датой <= бара)."""
    sigma_dict = {}
    vp = vpred_df[vpred_df["ticker"] == ticker].sort_values("date")
    vp_dates = pd.to_datetime(vp["date"].values)
    for hname in ["h1", "h5", "h22"]:
        col = f"sigma_{hname}"
        if col not in vp.columns:
            continue
        arr = np.full(n, np.nan)
        idx = np.searchsorted(vp_dates, bar_dates, side="right") - 1
        valid = idx >= 0
        arr[valid] = vp[col].values[idx[valid]]
        sigma_dict[hname] = arr
    return sigma_dict


def _jsonable(obj):
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o),
                      sort_keys=True)


def _horizon(params):
    if isinstance(params, dict):
        return params.get("horizon")
    return None


def pozicii_tikera(ticker, daily_df, vpred_df):
    """Возвращает (строки позиций, строки параметров) по одному тикеру."""
    tdf = daily_df[daily_df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    close = tdf["close"].values.astype(np.float64)
    high = tdf["high"].values.astype(np.float64)
    low = tdf["low"].values.astype(np.float64)
    open_arr = tdf["open"].values.astype(np.float64)
    volume = tdf["volume"].values.astype(np.float64)
    dates = pd.to_datetime(tdf["date"].values)
    n = len(close)
    log_ret = np.zeros(n)
    log_ret[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    ind = compute_base(close, high, low, open_arr, volume, False)
    sigma_dict = _sigma_dict(vpred_df, ticker, dates, n)

    rows, prm = [], []

    def put(res, sname, appr, years):
        v41._collect_positions(rows, res, sname, TF, ticker, appr, years, dates, log_ret, n)

    def put_params(sname, appr, per_year):
        for year, p in sorted(per_year.items()):
            prm.append((sname, appr, ticker, int(year), _jsonable(p), _horizon(p)))

    # ── S5 ──
    pc = v41.prepare_pivot_cache(daily_df, ticker, dates, False, tdf)
    a, a_par, _, a_ex = v41.approach_a_s5_v41(TF, close, high, low, open_arr, volume, ind,
                                              dates, False, log_ret, pc)
    put(a, "S5_PivotPoints", "A", A_TEST_YEARS)
    put_params("S5_PivotPoints", "A", {y: p for y, p in a_par.items()})
    b, b_par, _ = v41.approach_b_s5_v41(TF, close, high, low, volume, ind, dates, sigma_dict,
                                        False, log_ret, a_par, a_ex, pc)
    put(b, "S5_PivotPoints", "B", BCD_TEST_YEARS)
    put_params("S5_PivotPoints", "B", b_par)
    _cd("S5", "S5_PivotPoints", a, dates, sigma_dict, log_ret, n, put, put_params)

    # ── S6 ──
    vc, sv, db = v41.prepare_vwap_cache_ext(close, high, low, volume, False, tdf, daily_df, ticker)
    a, a_par, _, a_ex = v41.approach_a_s6_v41(TF, close, high, low, open_arr, volume, ind,
                                              dates, False, log_ret, vc, sv, db)
    put(a, "S6_VWAP", "A", A_TEST_YEARS)
    put_params("S6_VWAP", "A", {y: p for y, p in a_par.items()})
    b, b_par, _ = v41.approach_b_s6_v41(TF, close, high, low, volume, ind, dates, sigma_dict,
                                        False, log_ret, a_par, a_ex, vc, sv, db)
    put(b, "S6_VWAP", "B", BCD_TEST_YEARS)
    put_params("S6_VWAP", "B", b_par)
    _cd("S6", "S6_VWAP", a, dates, sigma_dict, log_ret, n, put, put_params)
    _pozicii_2026(rows, prm, dict(close=close, high=high, low=low, open_arr=open_arr, volume=volume,
                                  ind=ind, dates=dates, log_ret=log_ret, n=n), sigma_dict, ticker)
    return rows, prm


def _pozicii_2026(rows, prm, d, sigma_dict, ticker):
    """Позиции 2026 (A, B, D; C в сохранённых нет): так их получил run_v4_2026_fix.py — прогон
    strategies_walkforward_v4 с test_year=2025 (годы подменены на [2025]), ансамбль года 2025 идёт
    до конца ряда и берётся на датах 2026. Код V41 год 2026 пропускает (V41:206 train_end >= n),
    а S5/S6 за 2026 в сохранённом файле считал V4 (старые pivot/VWAP-генераторы)."""
    close, high, low, volume = d["close"], d["high"], d["low"], d["volume"]
    dates, log_ret, n, ind = d["dates"], d["log_ret"], d["n"], d["ind"]
    sma = precompute_sma_cache(close, sorted(set(SIGNAL_GRIDS["S1"].get("ma_window", [])
                                                 + SIGNAL_GRIDS["S2"].get("bb_window", []))))
    dc = precompute_donchian_cache(high, low, SIGNAL_GRIDS["S3"].get("dc_window", []))
    st = precompute_supertrend_cache(high, low, close, SIGNAL_GRIDS["S4"].get("atr_period", []),
                                     SIGNAL_GRIDS["S4"].get("multiplier", []))
    vc = precompute_vwap_cache(close, high, low, volume, SIGNAL_GRIDS["S6"].get("vwap_window", []))
    P, S1, R1 = calc_pivot_daily(high, low, close, "classic")
    piv = {"classic": (P, S1, R1)}
    saved = (v4.A_TEST_YEARS, v4.BCD_TEST_YEARS)
    v4.A_TEST_YEARS, v4.BCD_TEST_YEARS = [2025], [2025]
    try:
        for sid in ("S5", "S6"):
            sname = STRATEGY_NAMES[sid]
            a, a_par, _, a_ex = v4.approach_a_v4(sid, TF, close, high, low, volume, d["open_arr"], ind,
                                                 sma, dc, st, vc, piv, None, dates, False, log_ret)
            b, b_par, _ = v4.approach_b_v4(sid, TF, close, high, low, volume, ind, sma, dc, st, vc,
                                           piv, None, dates, sigma_dict, False, log_ret, a_par, a_ex)
            dd, d_par, _ = v4.approach_d_v4(sid, TF, dates, a, sigma_dict, False, log_ret, n)
            for appr, res, par in (("A", a, a_par), ("B", b, b_par), ("D", dd, d_par)):
                v41._collect_positions(rows, {2026: res.get(2025)}, sname, TF, ticker, appr, [2026],
                                       dates, log_ret, n)
                if appr != "A" and 2025 in par:
                    prm.append((sname, appr, ticker, 2026, _jsonable(par[2025]), _horizon(par[2025])))
    finally:
        v4.A_TEST_YEARS, v4.BCD_TEST_YEARS = saved


def _cd(sid, sname, a_res, dates, sigma_dict, log_ret, n, put, put_params):
    c, c_par, _ = v41.approach_c_v41(sid, TF, dates, a_res, sigma_dict, False, log_ret, n)
    put(c, sname, "C", BCD_TEST_YEARS)
    put_params(sname, "C", c_par)
    d, d_par, _ = approach_d_v4(sid, TF, dates, a_res, sigma_dict, False, log_ret, n)
    put(d, sname, "D", BCD_TEST_YEARS)
    put_params(sname, "D", d_par)


def warmup():
    v41.warmup_numba_v41()
