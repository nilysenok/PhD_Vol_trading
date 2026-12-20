"""Development-only summaries for the synthetic or authorized S3 round 70 books."""

from dataclasses import replace

import numpy as np
import pandas as pd

import control_dev as c


M, K, T = c.old.M, c.old.K, c.old.T
NAMES = ("A", "B", "C", "K0", "K1")
SCENARIOS = ("close", "next", "main", "entry", "exit", "both")
HALVES = ("h1", "h2")
YEARS = tuple(range(2015, 2022))
EPS = 1e-12
PP = 100.0 / len(T)
METRICS = ("sharpe", "ret", "dd", "wr", "dd_port", "expo")


def _number(value):
    """JSON has no non-finite numeric values."""
    return float(value) if value is not None and np.isfinite(value) else None


def _net(wide):
    return wide.G - wide.C


def _double_fee(wide):
    return replace(wide, C=2 * wide.C, Ct=2 * wide.Ct)


def _windows(f):
    years = f.ds.year.to_numpy()
    row = np.asarray(f.row, dtype=bool)
    return {
        "full": (row, 7),
        "h1": (row & (years < 2019), 4),
        "h2": (row & (years >= 2019), 3),
        **{str(year): (row & (years == year), 1) for year in YEARS},
        **{f"omit{year}": (row & (years != year), 6) for year in YEARS},
    }


def _validate(f, books):
    dates = f.ds.to_numpy(dtype="datetime64[D]")
    if (
        dates.ndim != 1 or len(dates) != len(f.row) or not len(dates)
        or np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1])
        or dates[-1] > np.datetime64("2021-12-30")
    ):
        raise ValueError("invalid development calendar")
    row = np.asarray(f.row, dtype=bool)
    if row.any() and dates[row][0] < np.datetime64("2015-01-05"):
        raise ValueError("development mask includes warmup")
    shape = (len(dates), len(T))
    mask0 = books["K0"]["main"].M
    for name in NAMES:
        for scenario in SCENARIOS:
            wide = books[name][scenario]
            if not np.array_equal(np.asarray(wide.dates, dtype="datetime64[D]"), dates):
                raise ValueError(f"{name}/{scenario}: date keys differ")
            if not np.array_equal(wide.M, mask0):
                raise ValueError(f"{name}/{scenario}: observed ticker keys differ")
            if wide.scale != len(T) / 3:
                raise ValueError(f"{name}/{scenario}: unexpected scale")
            for key in ("P", "G", "C", "Ct", "E", "M"):
                values = getattr(wide, key)
                if values is None or values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"{name}/{scenario}: invalid {key}")
            if any(np.any(getattr(wide, key) < 0) for key in ("P", "C", "Ct")):
                raise ValueError(f"{name}/{scenario}: negative position or fee")


def _score(wide, rate, window):
    mask, years = window
    kal = K.stats_kal(wide, mask, years)
    if kal is None:
        return dict.fromkeys(METRICS)
    return {
        "sharpe": _number(M.sharpe(wide, mask, rate)),
        "ret": _number(kal["ret_k"]),
        "dd": _number(kal["dd"]),
        "wr": _number(M.ticker_rows(wide, mask, T).win_rate.mean()),
        "dd_port": _number(M.dd_port(wide, mask)),
        "expo": _number(kal["expo"]),
    }


def _scores(scenarios, rate, windows):
    by_scenario = {}
    regular = ("full", *HALVES)
    for name, wide in scenarios.items():
        labels = windows if name == "main" else regular
        by_scenario[name] = {label: _score(wide, rate, windows[label]) for label in labels}
    return by_scenario


def _changed(wide, ref):
    return (
        (np.abs(wide.P - ref.P) > EPS)
        | (np.abs(_net(wide) - _net(ref)) > EPS)
        | (np.abs(wide.C - ref.C) > EPS)
    )


def _month_info(f, changed, delta, mask, first_year, years):
    n = 12 * years
    dates = f.ds[mask]
    offsets = (dates.year.to_numpy() - first_year) * 12 + dates.month.to_numpy() - 1
    affected = np.bincount(offsets, weights=changed[mask].any(axis=1), minlength=n) > 0
    increments = np.bincount(offsets, weights=delta[mask].sum(axis=1) * PP, minlength=n)
    tickers = [ticker for ticker, flag in zip(T, changed[mask].any(axis=0)) if flag]
    return {
        "months": int(affected.sum()),
        "stocks": len(tickers),
        "tickers": tickers,
        "pp": _number(increments[affected].mean()) if affected.any() else None,
        "series": increments.tolist(),
        "affected": affected.tolist(),
        "months_start": f"{first_year}-01",
    }


def _resample_half(rng, monthly):
    increments = np.asarray(monthly["series"])
    affected = np.asarray(monthly["affected"], dtype=bool)
    n = len(affected)
    starts = rng.integers(n, size=(10000, n // 3))
    blocks = (starts[:, :, None] + np.arange(3)) % n
    counts = affected[blocks].sum(axis=(1, 2))
    sums = np.where(affected, increments, 0.0)[blocks].sum(axis=(1, 2))
    return np.divide(sums, counts, out=np.full(10000, -np.inf), where=counts > 0)


def _bootstrap_limits(values):
    ordered = np.sort(values)
    return {
        "q167": _number(ordered[166]),
        "q5": _number(ordered[4]),
        "empty": int(np.count_nonzero(np.isneginf(ordered))),
        "nonpositive": int(np.count_nonzero(ordered <= 0)),
    }


def _bootstrap(halves):
    rng = np.random.Generator(np.random.PCG64(131))
    first = _resample_half(rng, halves["h1"])
    second = _resample_half(rng, halves["h2"])
    return _bootstrap_limits(np.minimum(first, second))


def _equal_exposure(wide, ref, rows):
    exposure = float(wide.P[rows].sum() / len(T))
    reference = float(ref.P[rows].sum() / len(T))
    common = min(exposure, reference)
    effect = None
    if common > 0:
        effect = float(
            PP * (_net(wide)[rows].sum() * (common / exposure)
                  - _net(ref)[rows].sum() * (common / reference))
        )
    return {"candidate": exposure, "control": reference, "delta_pp": effect}


def _contribution(wide, ref, rows):
    wp, rp = wide.P[rows] > EPS, ref.P[rows] > EPS
    groups = {
        "added": wp & ~rp,
        "removed": rp & ~wp,
        "common": wp & rp,
        "flat": ~wp & ~rp,
    }
    output = {}
    for name, kept in groups.items():
        gross = wide.G[rows][kept]
        gross_ref = ref.G[rows][kept]
        fee = wide.C[rows][kept]
        fee_ref = ref.C[rows][kept]
        output[name] = {
            "cells": int(kept.sum()),
            "candidate_net_pp": float(PP * (gross - fee).sum()),
            "control_net_pp": float(PP * (gross_ref - fee_ref).sum()),
            "delta_gross_pp": float(PP * (gross - gross_ref).sum()),
            "delta_fee_pp": float(PP * (fee - fee_ref).sum()),
            "delta_net_pp": float(PP * ((gross - fee) - (gross_ref - fee_ref)).sum()),
        }
    output["added_less_removed_pp"] = (
        output["added"]["candidate_net_pp"] - output["removed"]["control_net_pp"]
    )
    return output


def _relative_metrics(scores, reference):
    output = {}
    for scenario, windows in scores.items():
        output[scenario] = {}
        for label, stats in windows.items():
            baseline = reference[scenario][label]
            output[scenario][label] = {
                key: (_number(stats[key] - baseline[key])
                      if stats[key] is not None and baseline[key] is not None else None)
                for key in METRICS
            }
    return output


def _price_contrasts(trading):
    """Difference in candidate-control effects, not a component PnL model."""
    contrasts = {}
    for label in ("full", *HALVES):
        main = trading["main"][label]
        entry = trading["entry"][label] - main
        exit_ = trading["exit"][label] - main
        both = trading["both"][label] - main
        contrasts[label] = {
            "entry_pp": entry,
            "exit_pp": exit_,
            "both_pp": both,
            "interaction_pp": both - entry - exit_,
            "main_vs_close_pp": main - trading["close"][label],
            "main_vs_next_pp": main - trading["next"][label],
        }
    return contrasts


def _comparison(f, books, reference, scores, baseline, windows):
    wide, ref = books["main"], reference["main"]
    delta = _net(wide) - _net(ref)
    changed = _changed(wide, ref)
    rows = windows["full"][0]
    halves = {
        label: _month_info(f, changed, delta, windows[label][0], first, span)
        for label, first, span in (("h1", 2015, 4), ("h2", 2019, 3))
    }
    trading = {}
    for scenario, book in books.items():
        diff = _net(book) - _net(reference[scenario])
        trading[scenario] = {
            label: float(PP * diff[windows[label][0]].sum())
            for label in ("full", *HALVES)
        }
    return {
        "coverage": halves,
        "changed_cells": int(changed[rows].sum()),
        "metrics_delta": _relative_metrics(scores, baseline),
        "trading_delta_pp": trading,
        "timing_delta_pp": _price_contrasts(trading),
        "omit_year_pp": {
            str(year): float(PP * delta[windows[f"omit{year}"][0]].sum()) for year in YEARS
        },
        "omit_ticker_pp": {
            ticker: float(PP * np.delete(delta[rows], j, axis=1).sum())
            for j, ticker in enumerate(T)
        },
        "equal_exposure": {
            label: _equal_exposure(wide, ref, windows[label][0]) for label in HALVES
        },
        "decomposition": {
            label: _contribution(wide, ref, windows[label][0]) for label in ("full", *HALVES)
        },
    }


def _positive(value):
    return value is not None and value > 0


def _decisions(scores, controls, bootstrap, books, row):
    failed, insufficient = [], []
    primary = controls["K0"]
    mechanism = controls["K1"]
    for name in ("full", *HALVES):
        if not _positive(scores["close"][name]["sharpe"]):
            failed.append(f"close_sharpe_{name}")
    close = scores["close"]["full"]["sharpe"]
    next_ = scores["next"]["full"]["sharpe"]
    if close is None or next_ is None or next_ < 0.5 * close:
        failed.append("next_sharpe")
    for name in HALVES:
        info = primary["coverage"][name]
        if info["months"] < 12 or info["stocks"] < 3:
            insufficient.append(f"K0_coverage_{name}")
        if info["pp"] is not None and not _positive(info["pp"]):
            failed.append(f"K0_monthly_effect_{name}")
        if not _positive(primary["metrics_delta"]["main"][name]["ret"]):
            failed.append(f"K0_annual_return_{name}")
        if not _positive(mechanism["trading_delta_pp"]["main"][name]):
            failed.append(f"K1_trading_delta_{name}")
        effect = mechanism["decomposition"][name]["added_less_removed_pp"]
        if not _positive(effect):
            failed.append(f"K1_added_less_removed_{name}")
        equal = primary["equal_exposure"][name]["delta_pp"]
        if equal is None:
            insufficient.append(f"K0_equal_exposure_{name}")
        elif equal < 0:
            failed.append(f"K0_equal_exposure_{name}")
        for scenario in ("both", "main_double_fee", "both_double_fee"):
            if not _positive(primary["trading_delta_pp"][scenario][name]):
                failed.append(f"K0_{scenario}_{name}")
    if not all(map(_positive, primary["omit_year_pp"].values())):
        failed.append("K0_omit_year")
    if min(primary["omit_ticker_pp"].values()) < 0:
        failed.append("K0_omit_ticker")
    if any(not _positive(bootstrap[key]) for key in ("q167", "q5")):
        failed.append("K0_bootstrap")
    # The event-time limit is checked outside this daily summary.
    peaks = {
        name: float(np.max(wide.P[row].sum(axis=1), initial=0.0) / len(T))
        for name, wide in books.items()
    }
    if max(peaks.values()) > 1 + EPS:
        failed.append("daily_capital")
    return failed, insufficient, peaks


def summarize(f, books):
    """Summarize A/B/C against the frozen K0 and timing-matched K1.

    Each book has six Wide scenarios on the full T-011 daily axis. The result
    records numerical admission only; order, U6, DSR and trade diagnostics
    must be checked independently before admission. No input is loaded here.
    """
    _validate(f, books)
    windows = _windows(f)
    rate = f.m.rate
    extended = {
        name: {
            **{scenario: books[name][scenario] for scenario in SCENARIOS},
            "main_double_fee": _double_fee(books[name]["main"]),
            "both_double_fee": _double_fee(books[name]["both"]),
        }
        for name in NAMES
    }
    metrics = {name: _scores(extended[name], rate, windows) for name in NAMES}
    output = {}
    for name in ("A", "B", "C"):
        controls = {
            ref: _comparison(
                f, extended[name], extended[ref], metrics[name], metrics[ref], windows
            )
            for ref in ("K0", "K1")
        }
        bootstrap = _bootstrap(controls["K0"]["coverage"])
        failed, insufficient, peaks = _decisions(
            metrics[name], controls, bootstrap, extended[name], windows["full"][0]
        )
        output[name] = {
            "metrics": metrics[name],
            "controls": controls,
            "bootstrap": bootstrap,
            "daily_capital_peak": peaks,
            "fail": failed,
            "insufficient": insufficient,
            "passes_numeric": not failed and not insufficient,
        }
    return output
