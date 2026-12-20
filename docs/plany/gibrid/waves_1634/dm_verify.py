"""Reproduce the five DM tables using only the two published H152_P22 archives."""

import csv
import hashlib
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import t as student


ROOT = Path(__file__).resolve().parent
R152 = ROOT.parent / "g006/significance/r152"
D0 = ROOT.parent / "g006/checks/d0"
CUT = NormalDist().inv_cdf(0.995)
PERIODS = ("full", "full_bez2022")
CASES = [(str(h), p) for h in (1, 5, 22) for p in PERIODS]


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def read(path, *keys):
    records = {}
    with path.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            if path.parent in (R152, D0) and row["rule"] != "H152_P22":
                continue
            key = tuple(row.pop(k) for k in ("h", "period", *keys))
            require(key[:2] in CASES and key not in records, (path, key))
            records[key] = row
    return records


def compare(actual, expected, label):
    if isinstance(expected, str):
        ok = actual == expected
    elif isinstance(expected, (int, np.integer)):
        ok = int(actual) == expected
    else:
        ok = math.isclose(float(actual), expected, rel_tol=1e-10)
    require(ok, (label, actual, expected))


def check_row(row, expected, label, exact=False):
    if exact:
        require(row.keys() == expected.keys(), (label, row.keys() ^ expected.keys()))
    for k, value in expected.items():
        compare(row[k], value, (label, k))


def windows(d, width):
    n = len(d)
    starts = np.maximum(0, np.arange(1 - width, n))
    stops = np.minimum(n, np.arange(1, n + width))
    raw = np.array([math.fsum(d[a:b]) for a, b in zip(starts, stops)])
    centered = raw - (stops - starts) * (math.fsum(d) / n)
    return starts, stops, raw, centered**2 / width


def bound(raw, counts, width, n, total, free):
    # Encode the Cauchy correction as one additional component of each vector.
    # With u = 1 / S > 0, equality holds on ||u R - N|| = sqrt(width) / CUT.
    # The origin lies inside the ball. Find the exit along the ray through R.
    r = np.r_[raw, math.fsum(raw) / math.sqrt(free)]
    sizes = np.r_[counts, sum(counts) / math.sqrt(free)] / n
    radius2 = width / CUT**2
    require(radius2 > sizes @ sizes and r @ r > 0, "no unique positive crossing")
    length = np.linalg.norm(r)
    unit = r / length
    projection = sizes @ unit
    offset = sizes - projection * unit
    root = length / (projection + math.sqrt(radius2 - offset @ offset))

    def floor(x):
        w = raw - counts * (x / n)
        return (math.fsum(w**2) + math.fsum(w)**2 / free) / width

    compare(root / math.sqrt(floor(root)), CUT, "threshold")
    minimum = floor(total)
    return minimum, total / math.sqrt(minimum), root


def synthetic():
    rng = np.random.default_rng(152)
    cases = 0
    for n, b in ((101, 1), (103, 3), (100, 7), (250, 22)):
        d = np.zeros(n)
        d[n // 2] = 1.
        left, right, _, energy = windows(d, b)
        compare(math.fsum(energy), 1 - b/n - (b*b - 1)/(3*n*n), "isolated impulse")
        for peak in (0, n // 2, n - 1):
            used = (left <= peak) & (right > peak)
            for _ in range(50):
                d = rng.uniform(-0.05, 0.05, n)
                d[peak] = 2.
                _, _, raw, energy = windows(d, b)
                total = math.fsum(d)
                minimum, cap, root = bound(raw[used], (right-left)[used], b, n,
                                           total, len(raw)-used.sum())
                require(0 < minimum <= math.fsum(energy), (n, b, peak))
                require((total > root) == (cap > CUT), (n, b, peak))
                cases += 1
    print(f"PASS {cases} synthetic bounds and 4 impulse identities")


def bootstrap(d, peak, ref, tables, case):
    n, block = len(d), 22
    rng = np.random.Generator(np.random.PCG64(6006))
    starts = rng.integers(n, size=(9999, math.ceil(n / block)), dtype=np.int64)
    compare(hashlib.sha256(starts.tobytes()).hexdigest(), ref["starts_sha256"], case)
    length = n - block * (starts.shape[1] - 1)
    centered = d - math.fsum(d) / n
    circular = np.r_[centered, centered[:block-1]]
    views = np.lib.stride_tricks.sliding_window_view(circular, block)
    sums = views.sum(axis=1)[starts[:, :-1]].sum(axis=1)
    sums += views[:, :length].sum(axis=1)[starts[:, -1]]
    hits = (((peak - starts[:, :-1]) % n) < block).sum(axis=1)
    hits += ((peak - starts[:, -1]) % n) < length
    threshold = abs(math.fsum(d)) - 1e-14
    for i, key in enumerate(("0", "1", "2", "3+")):
        use = np.minimum(3, hits) == i
        tables["bootstrap"][(*case, key)] = dict(
            reps=use.sum(), upper=(sums[use] >= threshold).sum(),
            lower=(sums[use] <= -threshold).sum())
    return (np.abs(sums) >= threshold).sum()


def split(d):
    return math.fsum(d[d > 0]), math.fsum(d[d < 0])


def reproduce(case, entries, lag_ref, ref, d0, tables):
    horizon, period = case
    h = int(horizon)
    grouped = {kind: {} for kind in ("date", "year", "ticker")}
    for (a, b, kind, key), row in entries.items():
        if (a, b) == case:
            grouped[kind][key] = float(row["delta"])
    days = sorted(grouped["date"])
    years = np.array([day[:4] for day in days])
    require(("2022" in years) == (period == "full"), case)
    d = np.array([grouped["date"][s] for s in days])
    n = len(d)
    total = math.fsum(d)
    width = max(h, 1 + math.floor(4 * (n / 100)**(2/9)))
    peak = np.argmax(abs(d))
    left, right, raw, energy = windows(d, width)
    variance = math.fsum(energy)
    centered = d - total / n
    terms = []
    for j in range(width):
        gamma = math.fsum(centered[j:] * centered[:n-j]) / n
        term = gamma if j == 0 else 2 * (1 - j / width) * gamma
        terms.append(term)
        check_row(lag_ref[(*case, str(j))], dict(gamma=gamma, term=term), (case, j))
    compare(variance, n * math.fsum(terms), (case, "Bartlett"))
    inside = years[left] == years[right - 1]
    win_year = np.where(inside, years[left], "cross")
    shares = []
    for year in [*np.unique(years), "cross"]:
        mask = win_year == year
        share = math.fsum(energy[mask]) / variance
        shares.append(share)
        if year == "cross":
            row = dict.fromkeys(("n", "gains", "losses", "net", "pos_fraction", "median"), "")
        else:
            a = d[years == year]
            gains, losses = split(a)
            compare(grouped["year"][year], math.fsum(a), (case, year))
            row = dict(n=len(a), gains=gains, losses=losses, net=math.fsum(a),
                       pos_fraction=np.mean(a > 0), median=np.median(a))
        tables["annual"][(*case, year)] = dict(row, n_windows=mask.sum(), V_share=share)
    compare(math.fsum(shares), 1.0, case)
    selections = {"peak": (left <= peak) & (right > peak)}
    if period == "full":
        selections["year2022"] = win_year == "2022"
    for label, used in selections.items():
        first, stop = min(left[used]), max(right[used])
        m = used.sum()
        floor, cap, root = bound(raw[used], (right - left)[used], width, n, total, len(raw)-m)
        require(0 < floor <= variance and (cap <= CUT) == (total <= root), (case, label))
        share = math.fsum(energy[used]) / variance
        tables["bounds"][(*case, label)] = dict(
            first=days[first], last=days[stop - 1], n_dates=stop-first, n_windows=m,
            fixed_sum=math.fsum(d[first:stop]), total=total, window_share=share,
            floor_V=floor, dm_cap_at_S=cap, necessary_S_gt=root,
            root_over_S=root/total, blocked_at_S=int(total <= root))
        print(f"h{h:2d} {period:12} {label:8} V={share:8.4%} DM<={cap:.6f} S>{root:.8f}")

    tickers = grouped["ticker"]
    require(len(tickers) == 17, case)
    compare(math.fsum(tickers.values()), total, (case, "tickers"))
    for key, delta in tickers.items():
        tables["tickers"][(*case, key)] = dict(delta=delta, share=delta/total)
    quarters = {}
    for day, delta in zip(days, d):
        key = day[:4], (int(day[5:7]) - 1) // 3
        quarters[key] = quarters.get(key, 0) + delta
    dm = total / math.sqrt(variance)
    p2 = math.erfc(abs(dm) / math.sqrt(2))
    hln = dm * math.sqrt((n - h) * (n - h + 1)) / n
    p2_hln = 2 * student.sf(abs(hln), n - 1)
    count = bootstrap(d, peak, d0, tables, case)
    gains, losses = split(d)
    ordered = np.sort(d)
    ranked = sorted(tickers, key=tickers.get)
    summary = dict(T=n, lag=width-1, total=total, mean_d=total/n, lrv=variance/n, dm=dm,
                   p2=p2, p2_hln=p2_hln, exceed=count, p_boot=(1 + count)/10000,
                   positive_days=np.mean(d > 0), positive_tickers=sum(v > 0 for v in tickers.values()),
                   positive_years=sum(v > 0 for v in grouped["year"].values()))
    check_row(ref, dict(summary, dm_hln=hln), (case, "r152"))
    check_row(d0, dict(T=n, lag=width-1, sum_d=total, dm=dm, p2=p2, dm_hln=hln,
                       p2_hln=p2_hln, bootstrap_count=count, lrv=variance/n), (case, "D0"))
    tables["overview"][case] = dict(
        summary, holm9=float(ref["holm9"]), gamma0=terms[0], lag_share=1-terms[0]*n/variance,
        peak=days[peak], peak_d=d[peak], median=np.median(d), gains=gains, losses=losses,
        top5_gain_share=math.fsum(ordered[-5:])/gains, top5_loss_share=math.fsum(ordered[:5])/losses,
        worst_date=days[d.argmin()], worst=d.min(), positive_quarters=sum(v > 0 for v in quarters.values()),
        quarters=len(quarters), top3_tickers_share=math.fsum(tickers[s] for s in ranked[-3:])/total,
        least_ticker=ranked[0], least_delta=tickers[ranked[0]],
        losing_tickers=" ".join(sorted(s for s in tickers if tickers[s] < 0)))


def main():
    synthetic()
    contrib = read(R152 / "contributions.csv", "axis", "key")
    witness = read(D0 / "CONTRIBUTIONS.csv", "kind", "key")
    require(contrib.keys() == witness.keys() and len(contrib) == 13401, "contribution keys")
    for key, row in contrib.items():
        compare(row["delta"], float(witness[key]["d"]), key)
    lags = read(R152 / "lags.csv", "j")
    lag_d0 = read(D0 / "LAGS.csv", "j")
    require(lags.keys() == lag_d0.keys() and len(lags) == 78, "lag keys")
    for key, row in lags.items():
        check_row(row, dict(gamma=float(lag_d0[key]["gamma"]),
                            term=float(lag_d0[key]["contribution"])), key)
    refs = read(R152 / "summary.csv")
    check = read(D0 / "SUMMARY.csv")
    require(refs.keys() == check.keys() == set(CASES), "summary keys")
    columns = dict(annual=["year"], overview=[], bounds=["restriction"],
                   bootstrap=["peak_repetitions"], tickers=["ticker"])
    tables = {name: {} for name in columns}
    for case in CASES:
        reproduce(case, contrib, lags, refs[case], check[case], tables)
    for period in PERIODS:
        rows = tables["overview"]
        keys = sorted((k for k in rows if k[1] == period), key=lambda k: rows[k]["p2"])
        holm = 0
        for key, factor in zip(keys, (3, 2, 1)):
            holm = min(1., max(holm, rows[key]["p2"] * factor))
            compare(refs[key]["holm3"], holm, key)
            rows[key]["holm3"] = holm
    for name, keys in columns.items():
        actual = read(ROOT / "dm" / (name + ".csv"), *keys)
        require(actual.keys() == tables[name].keys(), (name, actual.keys() ^ tables[name].keys()))
        for key, expected in tables[name].items():
            check_row(actual[key], expected, (name, key), exact=True)
        print(f"PASS {name} {len(actual)} rows")
    print("PASS 13401 contributions, 78 lag terms, 6 bootstrap matrices. Holm 9 from r152.")


if __name__ == "__main__":
    main()
