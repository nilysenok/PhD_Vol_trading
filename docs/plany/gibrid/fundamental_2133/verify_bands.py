"""Read-only replay of the 16 x 23 DEV contrasts for each of the two released years.

Run from repository root with GIBRID_CACHE pointing to the signed 1634 bank:
python3 -B -m docs.plany.gibrid.fundamental_2133.verify_bands
"""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import inputs, verify_extend, verify_features, verify_path

HERE = Path(__file__).resolve().parent
RESULT = HERE / "result"
RECEIPT_SHA = "384a08bbff4c313e1393fb10485e0d1c4dc182a20a441c8afd95b5c2e3fbe6f0"
YEARS = {2016: "full", 2018: "T2019"}
MODELS = range(2134, 2144)
BLOCKS = (5, 22, 44)
REPS = 4096
ATOL = 1e-12


def require(test, why):
    if not test:
        raise ValueError(why)


def match(actual, expected, label, atol=ATOL):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol,
                               equal_nan=False, err_msg=label)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def filecheck(path, digest):
    require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == digest, str(path))


def check_lock():
    receipt = RESULT / "RECEIPT.json"
    filecheck(receipt, RECEIPT_SHA)
    info = json.loads(receipt.read_text())
    require(info["completed"] and info["evaluated"] == 3960 and info["panels"] == 0,
            "Expected the completed 2134-2143 DEV packet")
    for name in ("LOCK.json", "parameters.npz", "trail.csv", "INTENT.json"):
        filecheck(RESULT / name, info["outputs"][name])
    code = json.loads((RESULT / "INTENT.json").read_text())["code"]
    for name in ("inputs.py", "verify_path.py", "verify_features.py", "verify_extend.py",
                 "../waves_1634/SEAL.json", "../waves_1634/settlement.py", "../waves_884/bars.py"):
        filecheck(HERE / name, code[name])
    return json.loads((RESULT / "LOCK.json").read_text())


def digest(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def design():
    # Order from DESIGN.md. Every coefficient row acts on the ten released daily losses.
    rows = {}
    eye = np.eye(len(MODELS))
    for new, old in ((4, 0), (1, 0), (2, 1), (4, 2), (4, 3)):
        for more in (0, 1):
            a, b = 2 * new + more, 2 * old + more
            rows[f"{MODELS[a]}-{MODELS[b]}"] = eye[a] - eye[b]
    for b in range(0, 10, 2):
        rows[f"{MODELS[b+1]}-{MODELS[b]}"] = eye[b+1] - eye[b]
    rows["interaction"] = rows["2143-2142"] - rows["2135-2134"]
    np.testing.assert_array_equal(rows["interaction"], rows["2143-2135"] - rows["2142-2134"])
    return list(rows), np.stack(list(rows.values()))


def bank_year(key):
    """Read only the three existing annual calendars, never release or fit a model."""
    folder = Path(os.environ["GIBRID_CACHE"])
    hashes = json.loads((HERE.parent / "waves_1634" / "SEAL.json").read_text())
    require(json.loads((folder / "seal.json").read_text()) == hashes, "Cache seal")
    anchors = {}
    for h in (1, 5, 22):
        name = f"{key}_{h}"
        path = folder / (name + ".npz")
        filecheck(path, hashes[name])
        with np.load(path, allow_pickle=False) as src:
            anchors[h] = (src["s"], src["v"], src["y"])
    return anchors


def year_data(year, lock, params):
    """The first path verifies bytes only. All statistics use the independently rebuilt path."""
    tag = YEARS[year]
    key = f"{tag}_{year}"
    anchors = bank_year(key)
    s = anchors[1][0]
    end = np.datetime64(f"{year}-12-31")
    source, alt = inputs.histories(tag)
    base, x = inputs.make(source, s)
    target, dates = inputs.targets(source, s, end)
    b, features = verify_features.make(alt, s)
    y, v = verify_path.targets([(d, r) for d, r, _ in alt], s, end)
    np.testing.assert_array_equal(dates, v)
    np.testing.assert_array_equal(y > 0, target > 0)
    match(target, y, "Independent daily RV", 1e-13)
    for h in range(1, 23):
        j = h - 1
        day = v[:, :, j]
        vals = np.where(np.isnat(day), np.nan, target[:, :, j])
        if h in anchors:
            origins, canonical, vals = anchors[h]
            np.testing.assert_array_equal(origins, s)
            np.testing.assert_array_equal(canonical, day)
            np.testing.assert_array_equal(vals > 0, y[:, :, j] > 0)
            match(np.where(vals > 0, vals, 0.), y[:, :, j], "Anchor RV", 1e-13)
        seal = lock[f"{key}_{h}"]
        require(digest(day.astype("int64")) == seal["dates"] and digest(vals) == seal["labels"],
                f"Signed labels or dates {key} {h}")
    require(np.all((v[y > 0] > np.broadcast_to(s[:, None, None], v.shape)[y > 0]) &
                   (v[y > 0] <= end)), "Invalid target horizon")

    level = np.log(base / .0004)
    leave_out = (level.sum(axis=1, keepdims=True) - level) / 16
    core = np.concatenate((x[:, :, :45], level[:, :, None], leave_out[:, :, None]), axis=2)
    raw = (core, np.concatenate((core, x[:, :, 45:]), axis=2))
    verified = [verify_extend.extend(b, features, 1, bit) for bit in (0, 1)]
    forecasts = []
    for model in MODELS:
        beta = params[f"{key}_{model}"]
        bit = model % 2
        require(beta.shape == (22, 47 + 2 * bit), "Coefficient dimensions")
        sealed = base[:, :, None] * np.exp(np.einsum("tij,hj->tih", raw[bit], beta))
        for h in range(1, 23):
            require(digest(sealed[:, :, h-1]) == lock[f"{key}_{h}"]["forecasts"][str(model)],
                    f"Signed forecast {year} {model} {h}")
        f = b[:, :, None] * np.exp(np.dot(verified[bit], beta.T))
        require(np.isfinite(f).all() and (f > 0).all(), "Positive independent forecasts")
        np.testing.assert_allclose(f, sealed, atol=1e-10, rtol=0)
        np.testing.assert_allclose(f, sealed, atol=0, rtol=1e-10)
        forecasts.append(f)
    return y, v, np.stack(forecasts, axis=-1)


def daily_losses(y, v, forecasts):
    """First sum each procedure's own QLIKE on the union of target dates."""
    rows, names, horizons = np.nonzero(y > 0)
    values = y[rows, names, horizons]
    dates, slot = np.unique(v[rows, names, horizons], return_inverse=True)
    require(not np.isnat(dates).any(), "Missing day with positive outcome")
    counts = np.count_nonzero(y > 0, axis=0)
    require((counts > 0).all(), "Missing name or horizon")
    weights = 1 / (counts[names, horizons] * y.shape[1])
    match(np.bincount(horizons, weights=weights), np.ones(y.shape[-1]), "M17 weights")
    ratio = values[:, None] / forecasts[rows, names, horizons, :]
    losses = ratio - 1. - np.log(ratio)
    sums = np.zeros((len(dates), y.shape[-1], losses.shape[1]))
    np.add.at(sums, (slot, horizons), losses * weights[:, None])
    return dates, sums


def resample(days, width, starts):
    """Sum interval counts by boundary differences, folding the second calendar onto the first."""
    repeats, nblocks = starts.shape
    n = len(days)
    lengths = np.minimum(width, n - width * np.arange(nblocks))
    require(lengths.sum() == n and lengths.min() >= 1, "Last block")
    boundaries = np.zeros((repeats, 2 * n + 1), dtype=np.int16)
    row = np.arange(repeats)[:, None]
    np.add.at(boundaries, (row, starts), 1)
    np.add.at(boundaries, (row, starts + lengths), -1)
    freq = boundaries[:, :-1].cumsum(axis=1)
    counts = freq[:, :n] + freq[:, n:]
    require((counts >= 0).all() and (counts.sum(axis=1) == n).all(), "Circular counts")
    return np.dot((counts - 1).astype(float), days)


def simultaneous(days, width, rng):
    n = len(days)
    starts = rng.integers(0, n, size=(REPS, -(-n // width)))
    changes = resample(days, width, starts)
    centered = changes - changes.mean(axis=0)
    sd = np.sqrt(np.square(centered).sum(axis=0) / (REPS - 1))
    nonzero = sd > 1e-14
    require(nonzero.any(), "Degenerate family")
    scores = np.abs(changes[:, nonzero]) / sd[nonzero]
    sorted_max = np.sort(scores.max(axis=1))
    # Linear interpolation of the 119/120 order statistic.
    i, r = divmod((REPS - 1) * 119, 120)
    critical = ((120 - r) * sorted_max[i] + r * sorted_max[i+1]) / 120
    return sd, critical


def check_year(year, reference, trail, lock, params):
    y, v, forecasts = year_data(year, lock, params)
    dates, losses = daily_losses(y, v, forecasts)
    old = trail[(trail.branch == YEARS[year]) & (trail.block == str(year))]
    values = old.pivot(index="h", columns="round", values="loss").sort_index()
    np.testing.assert_array_equal(values.index, np.arange(1, 23))
    np.testing.assert_array_equal(values.columns, MODELS)
    match(losses.sum(axis=0), values.to_numpy(), f"All 220 annual QLIKE {year}")
    contrasts, weights = design()
    by_day = np.dot(losses, weights.T)
    paths = np.concatenate([by_day.mean(axis=1, keepdims=True), by_day], axis=1)
    days = paths.reshape(len(dates), -1)
    require(days.shape[1] == 368, "Incomplete simultaneous family")
    idx = pd.MultiIndex.from_product([range(23), contrasts], names=["h", "contrast"])
    ref = reference.loc[year].reindex(idx)
    require(ref.shape[0] == 368 and ref.notna().all().all(), "Incomplete comparison table")
    np.testing.assert_array_equal(ref.days, np.full(len(ref), len(dates)))
    delta = days.sum(axis=0)
    errors = [match(delta, ref.delta, "Contrasts")]
    np.testing.assert_array_equal(dates[np.argmin(days, axis=0)].astype(str), ref.best_day)
    errors.append(match(np.sort(days, axis=0)[5:].sum(axis=0), ref.rest5, "Rest after best five"))
    rng = np.random.default_rng(2134 + year)
    halves = []
    for width in BLOCKS:
        sd, critical = simultaneous(days, width, rng)
        half = critical * sd
        stored = ref[f"half_{width}"].to_numpy()
        errors.append(match(half, stored, f"{year} width {width}"))
        # No separate critical column. Each non-degenerate stored half-width implies this value.
        ok = sd > 1e-14
        err = match(stored[ok] / sd[ok], critical, f"{year} critical {width}", 1e-10)
        print(f"{year} block={width} max-t={critical:.12f} implied_error={err:.3g}")
        halves.append(half)
    envelope = np.max(halves, axis=0)
    errors.append(match(delta - envelope, ref.lower, "Lower envelope"))
    errors.append(match(delta + envelope, ref.upper, "Upper envelope"))
    for contrast in contrasts[:2]:
        i = idx.get_loc((0, contrast))
        print(f"{year} {contrast} mean={delta[i]:+.9f} "
              f"[{delta[i]-envelope[i]:+.9f}, {delta[i]+envelope[i]:+.9f}]")
    print(f"PASS {year} {len(dates)} dates 220 locked forecasts 368 contrasts max_error={max(errors):.3g}")


def synthetic():
    a = np.arange(21.).reshape(7, 3)
    starts = np.array([[6, 2, 6], [3, 5, 1], [1, 1, 1]])
    brute = [[(j + k) % len(a) for j in row for k in range(3)][:len(a)] for row in starts]
    np.testing.assert_array_equal(resample(a, 3, starts), a[brute].sum(axis=1) - a.sum(axis=0))
    y = np.array([[[1., 2.], [3., 0.]], [[2., 0.], [4., 7.]]])
    dates = np.array([[[1, 2], [1, 2]], [[2, 3], [3, 4]]], dtype="datetime64[D]")
    f = np.ones((*y.shape, 2))
    _, totals = daily_losses(y, dates, f)
    expected = (2. - 1 - np.log(2.))
    match(totals[1, 0], expected / 4, "Unequal samples, first horizon")
    match(totals[1, 1], expected / 2, "Repeated fact on second horizon")
    match(totals[0, 0], (3. - 1 - np.log(3.)) / 4, "Simultaneous names")
    np.testing.assert_array_equal(totals[2, 1], [0., 0.])


def main():
    synthetic()
    lock = check_lock()
    trail = pd.read_csv(RESULT / "trail.csv", float_precision="round_trip")
    check = pd.read_csv(HERE / "bands.csv", float_precision="round_trip")
    require(len(check) == 736 and set(check.year) == set(YEARS), "Invalid band coverage")
    reference = check.set_index(["year", "h", "contrast"], verify_integrity=True).sort_index()
    with np.load(RESULT / "parameters.npz", allow_pickle=False) as params:
        for year in YEARS:
            check_year(year, reference, trail, lock, params)
    print("PASS 736 simultaneous bands, 2208 half-widths, 6 critical values, no new evaluations")


if __name__ == "__main__":
    main()
