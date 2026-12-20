"""Validate the chosen C103 old-share model. No data loader or trading entry point."""
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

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
    require(source.index.equals(normalized.index) and source.dtypes.equals(normalized.dtypes)
            and source.columns.is_unique and len(source) > 0, "bar schema")
    require(source.vremya.equals(normalized.vremya) and source.vremya.is_unique
            and source.vremya.min() >= pd.Timestamp("2014-01-01"), "time identity")
    factors = scale(ticker, source.vremya)
    old = factors == 1
    v = source.volume.to_numpy()
    require(v.dtype.kind in "iuf" and np.isfinite(v).all() and (v >= 0).all(), "volume domain")
    changed = v[~old]
    # Require exact input and output integer representations for shares.
    if v.dtype.kind in "iu":
        require((changed <= np.iinfo(v.dtype).max // 100).all(), "volume overflow")
    require((v <= 2**53).all() and (v == np.floor(v)).all(), "volume integer precision")
    for x in np.unique(changed):
        require(int(float(int(x) * 100)) == int(x) * 100, "volume representation")
    actual_v = normalized.volume.to_numpy()
    require(np.array_equal(v.astype(float) * factors, actual_v.astype(float)), "volume multiplier")
    if v.dtype.kind in "iu":
        require(np.array_equal(actual_v[~old], changed * 100), "exact new shares")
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
    require(source.dtypes.equals(normalized.dtypes) and source.columns.is_unique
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
    require(raw.ticker.equals(norm.ticker) and raw.index.is_unique, "ticker identity")
    summary = {}
    for symbol, group in raw.groupby("ticker", sort=True):
        summary[symbol] = check_bars(symbol, group, norm.loc[group.index])
    check_payouts(sources["original_dividends"], sources["normalized_dividends"])
    # DPS is per last-cum unit. Test against the close in that same unit, not an ex-date quote.
    data = sources["original_dividends"]
    fixed = sources["normalized_dividends"]
    indices = raw.groupby([raw.ticker,raw.vremya.dt.normalize()]).tail(1)
    lookup = {(row.ticker, row.vremya.normalize()):idx for idx,row in indices.iterrows()}
    checked = 0
    for idx, row in data.iterrows():
        spot = lookup.get((row.ticker, row.last_cum))
        if spot is not None:
            check_yield(raw.at[spot,"close"], norm.at[spot,"close"], row.dps, fixed.at[idx,"dps"])
            checked += 1
    return dict(symbols=summary, yields=checked, missing_prices=len(data)-checked)
