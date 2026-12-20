"""DM diagnostic on six archived H152_P22 loss differentials. No model or panel loaders."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import runpy
from statistics import NormalDist

import numpy as np
import pandas as pd

from local_bound import calendar, close, limits, synthetic

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "g006"
D0 = BASE / "significance" / "r152"
AUDIT = BASE / "checks" / "d0"
# Use the independently checked lag decomposition and constants only. main() is not run.
D0_CHECK = runpy.run_path(str(AUDIT / "audit.py"))
RULE = "H152_P22"
PERIODS = ("full", "full_bez2022")
INDEX = ["h", "period"]
SERIES = pd.MultiIndex.from_product([[1, 5, 22], PERIODS], names=INDEX)


def load(path, keys=(), independent=False):
    df = pd.read_csv(path, float_precision="round_trip", dtype={"key": str})
    if independent:
        df = df.loc[df.rule == RULE].rename(columns={"kind": "axis", "d": "delta"})
    if not df.rule.eq(RULE).all():
        raise ValueError(f"Incorrect rule in {path}")
    df = df.set_index(INDEX + list(keys), verify_integrity=True).sort_index()
    if not df.index.to_frame(index=False).set_index(INDEX).index.unique().equals(SERIES):
        raise ValueError(f"Incorrect coverage in {path}")
    return df


def archives():
    s = load(D0 / "summary.csv")
    q = load(AUDIT / "SUMMARY.csv", independent=True)
    for k in ("T", "lag", "exceed"):
        np.testing.assert_array_equal(s[k], q["bootstrap_count" if k == "exceed" else k])
    for k in ("mean_d", "lrv", "dm", "p2", "dm_hln", "p2_hln", "p_boot"):
        close(s[k], q[k])
    for _, rows in s.groupby("period"):
        ranks = rows.sort_values("p2")
        close(np.maximum.accumulate(ranks.p2.to_numpy() * [3, 2, 1]).clip(max=1), ranks.holm3)
    keys = ("axis", "key")
    c = load(D0 / "contributions.csv", keys).delta
    ci = load(AUDIT / "CONTRIBUTIONS.csv", keys, True).delta
    pd.testing.assert_index_equal(c.index, ci.index)
    close(c, ci)
    labels = c.index.get_level_values("axis")
    if set(labels) != {"year", "date", "ticker"} or not np.isfinite(c).all():
        raise ValueError("Invalid D0 contributions")
    return s, q, c, load(D0 / "lags.csv", ("j",))


def series(c, h, period):
    sample = c.loc[(h, period)]
    dates = pd.to_datetime(sample.loc["date"].index, format="%Y-%m-%d")
    d = sample.loc["date"].to_numpy()
    tickers = sample.loc["ticker"]
    by_year = sample.loc["year"]
    years = set(range(2017, 2025 + 1)) - ({2022} if period == PERIODS[1] else set())
    if not (dates.is_monotonic_increasing and dates.is_unique and set(dates.year) == years):
        raise ValueError("Unexpected issue dates")
    if len(tickers) != 17 or list(map(int, by_year.index)) != sorted(years):
        raise ValueError("Incorrect years or tickers")
    close([d[dates.year == year].sum() for year in sorted(years)], by_year)
    close(tickers.sum(), d.sum())
    return dates, d, tickers


def bootstrap(d, peak, reference):
    """Reuse the D0 randomization exactly and count peak occurrences by circular distance."""
    seed, reps, block = (D0_CHECK[k] for k in ("SEED", "REPS", "BLOCK"))
    t = len(d)
    m = (t + block - 1) // block
    start = np.random.Generator(np.random.PCG64(seed)).integers(0, t, (reps, m), dtype=np.int64)
    if hashlib.sha256(start.tobytes()).hexdigest() != reference.starts_sha256:
        raise ValueError("Independent D0 starting indices mismatch")
    length = np.minimum(block, t - np.arange(m) * block)
    count = (((peak - start) % t) < length).sum(axis=1)
    prefix = np.r_[0., np.resize(d - d.mean(), t + block).cumsum()]
    null = (prefix[start + length] - prefix[start]).sum(axis=1)
    # Check circular membership, wraparound and the last partial block via explicit indices.
    for i in range(0, reps, 256):
        indices = ((start[i:i+256, :, None] + np.arange(block)) % t).reshape(-1, m * block)[:, :t]
        np.testing.assert_array_equal((indices == peak).sum(axis=1), count[i:i+256])
        np.testing.assert_allclose((d - d.mean())[indices].sum(axis=1), null[i:i+256],
                                   rtol=1e-10, atol=1e-13)
    limit = abs(d.sum()) - 1e-14
    upper, lower = null >= limit, null <= -limit
    if limit <= 0 or upper.sum() + lower.sum() != reference.bootstrap_count:
        raise ValueError("Independent D0 bootstrap count mismatch")
    close((upper.sum() + lower.sum() + 1) / (reps + 1), reference.p_boot)
    for k, label in enumerate(["0", "1", "2", "3+"]):
        mask = np.minimum(count, 3) == k
        yield dict(peak_repetitions=label, reps=mask.sum(), upper=upper[mask].sum(),
                   lower=lower[mask].sum())


def breadth(d, dates, tickers):
    wins, losses = d[d > 0], d[d < 0]
    quarters = pd.Series(d).groupby(dates.to_period("Q")).sum()
    return dict(median=np.median(d), gains=wins.sum(), losses=losses.sum(),
                top5_gain_share=np.sort(wins)[-5:].sum() / wins.sum(),
                top5_loss_share=np.sort(losses)[:5].sum() / losses.sum(),
                worst_date=dates[d.argmin()].date(), worst=d.min(),
                positive_quarters=(quarters > 0).sum(), quarters=len(quarters),
                top3_tickers_share=tickers.nlargest(3).sum() / d.sum(),
                least_ticker=tickers.idxmin(), least_delta=tickers.min(),
                losing_tickers=" ".join(tickers[tickers < 0].index))


def collect():
    synthetic()
    summary, independent, contributions, lags = archives()
    table = {k: [] for k in ("overview", "bounds", "annual", "bootstrap", "tickers")}
    previous = {}
    for h, period in SERIES:
        meta = dict(h=h, period=period)
        dates, d, papers = series(contributions, h, period)
        pd.testing.assert_index_equal(previous.setdefault(period, dates), dates)
        pd.testing.assert_index_equal(previous.setdefault("papers", papers.index), papers.index)
        if period == "full":
            previous["retained"] = dates[dates.year != 2022]
        else:
            pd.testing.assert_index_equal(previous["retained"], dates)
        r = summary.loc[(h, period)]
        ref = independent.loc[(h, period)]
        b = int(r.lag) + 1
        variance = len(d) * r.lrv
        area = list(limits(d, dates, b, variance, period == "full"))
        table["bounds"].extend(dict(**meta, **row) for row in area)

        stats, gamma, terms = D0_CHECK["decomposition"](d, h)
        for k in ("T", "lag", "mean_d", "lrv", "dm", "p2", "dm_hln", "p2_hln"):
            close(stats[k], r[k])
        close(stats["sum_d"], r.total)
        close((papers > 0).sum(), r.positive_tickers)
        close((d > 0).mean(), r.positive_days)
        archived = lags.loc[(h, period)]
        np.testing.assert_array_equal(archived.index, np.arange(b))
        close(gamma, archived.gamma)
        close(terms, archived.term)
        peak = int(np.argmax(abs(d)))
        info = {k: r[k] for k in ("T", "lag", "total", "mean_d", "lrv", "dm", "p2",
                "holm3", "holm9", "p2_hln", "exceed", "p_boot", "positive_days",
                "positive_tickers", "positive_years")}
        table["overview"].append(dict(**meta, **info, gamma0=gamma[0],
            lag_share=terms[1:].sum() / r.lrv, peak=dates[peak].date(), peak_d=d[peak],
            **breadth(d, dates, papers)))
        years = calendar(d, dates, b, variance)
        close(sum(row["net"] > 0 for row in years[:-1]), r.positive_years)
        table["annual"].extend(dict(**meta, **row) for row in years)
        table["bootstrap"].extend(dict(**meta, **row) for row in bootstrap(d, peak, ref))
        table["tickers"].extend(dict(**meta, ticker=t, delta=value, share=value / r.total)
                                for t, value in papers.items())
    if len(table["bounds"]) != 9 or len(table["bootstrap"]) != 24:
        raise ValueError("Incomplete diagnostic results")
    return table, len(contributions)


def verify_roots(bounds):
    """Second numerical route. Direct slices of the audit archive and bisection."""
    daily = {k: [] for k in SERIES}
    with (AUDIT / "CONTRIBUTIONS.csv").open() as stream:
        for record in csv.DictReader(stream):
            if record["rule"] == RULE and record["kind"] == "date":
                key = (int(record["h"]), record["period"])
                daily[key].append((record["key"], float(record["d"])))
    for row in bounds:
        h = row["h"]
        x = sorted(daily[h, row["period"]])
        n = len(x)
        b = max(h, 1 + int(4 * (n / 100) ** (2 / 9)))
        if row["restriction"] == "peak":
            k = max(range(n), key=lambda j: abs(x[j][1]))
            spans = [x[j:j+b] for j in range(k-b+1, k+1)]
        else:
            year = [r for r in x if r[0].startswith("2022-")]
            spans = [year[j:j+b] for j in range(len(year)-b+1)]
        if (len(spans), spans[0][0][0], spans[-1][-1][0]) != (
                row["n_windows"], str(row["first"]), str(row["last"])):
            raise ValueError("Unexpected fixed windows")
        lo, hi = 0., 1.
        for _ in range(60):
            mid = (lo + hi) / 2
            w = [math.fsum(item[1] - mid / n for item in span) for span in spans]
            other = n + b - 1 - len(spans)
            w.extend([-math.fsum(w) / other] * other)
            sigma = math.sqrt(math.fsum(u * u for u in w) / b)
            if mid / sigma > NormalDist().inv_cdf(.995):
                hi = mid
            else:
                lo = mid
        close(mid, row["necessary_S_gt"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without rewriting")
    args = parser.parse_args()
    table, n = collect()
    verify_roots(table["bounds"])
    for name, rows in table.items():
        path = HERE / (name + ".csv")
        result = pd.DataFrame(rows).to_csv(index=False, float_format="%.12g")
        if args.check:
            if path.read_text() != result:
                raise ValueError(f"Reproduction failure in {name}")
        else:
            path.write_text(result)
    print(f"PASS A 6 H152_P22 series, {n} contributions, lag terms, DM, HLN, Holm3")
    print("PASS B 9 local bounds, direct bisection, annual partition, synthetic cases")
    print("PASS C 6 D0 bootstrap counts and start hashes, 5 CSV", "checked" if args.check else "written")


if __name__ == "__main__":
    main()
