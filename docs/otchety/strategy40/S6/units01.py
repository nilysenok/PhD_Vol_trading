"""Validate the chosen C103 old-share model. No data loader or trading entry point."""
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSE = frozenset("AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split())
AT = pd.Timestamp("2015-01-20")
PRICE = ["open", "high", "low", "close"]
EPS = np.finfo(float).eps
PINS = {
    "c103_units.py": "8c4686b2615ec0ad7e81bd7eae3c098d8203542e3340860bfcdbf769cc443f57",
    "c103_unit_actions.json": "e802b2d7cfa52dcd7de5206b60aae9fd076a06c9bfd8d66bfababb43e6e7220c",
    "c105_inputs.py": "1c9b35d8e322b1d845c2148f22adb101dbaac0d1b18c392fd09a331cb3b9d6d0",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_sources():
    folder = Path(__file__).resolve().parents[5] / "PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi"
    for name, expected in PINS.items():
        require(sha256((folder/name).read_bytes()).hexdigest() == expected, "changed unit method")
    return folder


def verify_action(actions):
    require(len(actions) == 1, "corporate action count")
    row = actions[0]
    require(row["ticker"] == "IRAO" and row["effective_timestamp_moscow"] == "2015-01-20 00:00:00"
            and all(type(row[k]) is int and row[k] == 100 for k in (
                "price_divisor", "volume_multiplier", "dividend_divisor", "old_shares_per_new_share")),
            "unit action")


def scale(ticker, stamps):
    dates = pd.DatetimeIndex(stamps)
    require(not dates.hasnans and dates.tz is None and dates.is_monotonic_increasing, "order or time zone")
    require((dates < pd.Timestamp("2021-12-31")).all(), "upper bound")
    return np.where((ticker == "IRAO") & (dates >= AT), 100, 1)


def check_bars(ticker, source, normalized):
    require(source.index.identical(normalized.index) and source.index.is_unique and source.dtypes.equals(normalized.dtypes)
            and source.columns.is_unique and len(source) > 0, "bar schema")
    require(source.vremya.equals(normalized.vremya) and source.vremya.is_unique
            and source.vremya.min() >= pd.Timestamp("2014-01-01"), "time identity")
    factors = scale(ticker, source.vremya)
    old = factors == 1
    v = source.volume.to_numpy()
    require(v.dtype.kind in "iuf" and np.isfinite(v).all() and (v >= 0).all(), "volume domain")
    changed = v[~old]
    actual_v = normalized.volume.to_numpy()
    if v.dtype.kind in "iu":
        require((changed <= np.iinfo(v.dtype).max // 100).all(), "volume overflow")
        if (v > 2**53).any():
            require(all(int(float(x)) == int(x) for x in np.unique(v[v>2**53])), "input precision")
        for x in np.unique(changed):
            require(int(float(int(x) * 100)) == int(x) * 100, "volume representation")
        require(np.array_equal(actual_v[~old], changed * 100), "exact new shares")
    else:
        require(v.dtype == np.dtype(float), "volume precision")
    with np.errstate(over="raise", invalid="raise", under="raise"):
        require(np.array_equal(v.astype(float)*factors, actual_v.astype(float)), "volume multiplier")
    for key in PRICE + ["volume"]:
        raw = source[key].to_numpy()
        obs = normalized[key].to_numpy()
        require(raw[old].tobytes() == obs[old].tobytes(), "prefix or unrelated paper")
        if key == "volume":
            continue
        require(raw.dtype == np.dtype(float) and np.isfinite(raw).all() and (raw > 0).all()
                and (obs > 0).all(), "price domain")
        require(np.array_equal(obs, raw / factors), "price divisor")
        with np.errstate(over="raise", invalid="raise", under="raise"):
            x, y = raw * v, obs * actual_v
            require(np.isfinite(y).all() and np.allclose(x, y, atol=0., rtol=4*EPS), "P times V")
    return dict(bars=len(v), unchanged=int(old.sum()), adjusted=int((~old).sum()))


def check_payouts(source, normalized):
    require(source.index.identical(normalized.index) and source.index.is_unique
            and source.dtypes.equals(normalized.dtypes) and source.columns.is_unique
            and source[["ticker","last_cum"]].equals(normalized[["ticker","last_cum"]]), "DPS keys")
    for name, group in source.groupby("ticker"):
        factors = scale(name, group.last_cum)
        values = group.dps.to_numpy()
        other = normalized.loc[group.index, "dps"].to_numpy()
        old = factors == 1
        require(np.isfinite(values).all() and (values >= 0).all() and
                np.array_equal(other, values / factors), "DPS scale")
        require(values[old].tobytes() == other[old].tobytes(), "DPS prefix")
        for a,b,k in zip(values, other, factors):
            require(float(Fraction(float(a)) / int(k)) == b and (a == 0 or b > 0), "rounded DPS")


def check_yield(raw_price, normalized_price, raw_dps, normalized_dps):
    require(all(math.isfinite(x) for x in (raw_price, normalized_price, raw_dps, normalized_dps))
            and min(raw_price, normalized_price) > 0, "yield domain")
    actual = Fraction(float(normalized_dps)) / Fraction(float(normalized_price))
    source = Fraction(float(raw_dps)) / Fraction(float(raw_price))
    require(abs(actual-source) <= abs(source) * Fraction.from_float(4*EPS), "DPS per price")


def prefix_units(ticker, times):
    factors = scale(ticker, times)
    require(len(factors) == 3 and len(set(factors)) == 1, "changed prefix units")
    return int(factors[0])


def verify_selected(sources):
    verify_action(sources["unit_actions"])
    raw = sources["original_raw"]
    norm = sources["normalized_raw"]
    require(raw.index.identical(norm.index) and raw.index.is_unique and not raw.index.hasnans
            and raw.columns.is_unique and raw.dtypes.equals(norm.dtypes)
            and not raw.ticker.isna().any() and set(raw.ticker) == UNIVERSE
            and raw.ticker.equals(norm.ticker), "ticker identity")
    summary = {}
    for symbol, group in raw.groupby("ticker", sort=True, observed=True):
        summary[symbol] = check_bars(symbol, group, norm.loc[group.index])
    data = sources["original_dividends"]
    fixed = sources["normalized_dividends"]
    require(data.columns.tolist() == ["ticker", "last_cum", "dps"] and not data.isna().any().any()
            and not data.index.hasnans and all(type(t) is str and t for t in data.ticker)
            and data.last_cum.dt.normalize().equals(data.last_cum), "DPS projection")
    check_payouts(data,fixed)
    # Match the exact last-cum date. Never substitute another instrument or forward-fill.
    indices = raw.groupby([raw.ticker,raw.vremya.dt.normalize()],observed=True).tail(1)
    lookup = {(row.ticker, row.vremya.normalize()):idx for idx,row in indices.iterrows()}
    limits = raw.groupby("ticker",observed=True).vremya.agg(["min","max"])
    missed = dict(outside_universe=[],before_first=[],after_last=[],missing_own_day=[])
    checked = 0
    for idx, row in data.iterrows():
        spot = lookup.get((row.ticker, row.last_cum))
        if spot is not None:
            check_yield(raw.at[spot,"close"], norm.at[spot,"close"], row.dps, fixed.at[idx,"dps"])
            checked += 1
        elif row.ticker not in UNIVERSE:
            missed["outside_universe"].append(int(idx))
        elif row.last_cum < limits.at[row.ticker,"min"].normalize():
            missed["before_first"].append(int(idx))
        elif row.last_cum > limits.at[row.ticker,"max"].normalize():
            missed["after_last"].append(int(idx))
        else:
            missed["missing_own_day"].append(int(idx))
    counts = {name:len(keys) for name,keys in missed.items()}
    require(sum(counts.values()) + checked == len(data), "payout reconciliation")
    return dict(symbols=summary, payouts=len(data), yields=checked, missing_prices=len(data)-checked,
                reason_counts=counts, missing_indices=missed)
