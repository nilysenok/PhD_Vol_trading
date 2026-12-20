"""Reproduce the two regime relaxations for locked DEV forecasts of 2142."""

import csv
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from ..waves_1634 import bank, settlement
from . import extend, inputs, verify_effects, verify_extend, verify_features


ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 5, 22)
TOL = 1e-11


def _raw(r, w):
    """Direct weighted loss at the best constant for these individual cells."""
    c = np.sum(w * r) / np.sum(w)
    ratio = r / c
    return np.sum(w * (ratio - 1 - np.log(ratio)))


def _costs(r, w, exhaustive=False):
    """C[i,j] is the minimum over a common scale on the half-open interval [i,j)."""
    n = len(r)
    cost = np.full((n+1, n+1), np.inf)
    # Keep one accumulator per possible start and per security. Add one
    # morning at a time, with no subtraction of large prefix statistics.
    mass, moment, logarithm = np.zeros((3, *r.shape))
    for stop in range(1, n+1):
        j = stop - 1
        mass[:stop] += w[j]
        moment[:stop] += w[j] * r[j]
        logarithm[:stop] += w[j] * np.log(r[j])
        m = mass[:stop]
        p = moment[:stop]
        # d/dc of the sum is sum(w)/c - sum(w*r)/c**2.
        center = p.sum(axis=1, keepdims=True) / m.sum(axis=1, keepdims=True)
        cost[:stop, stop] = (p/center - m - logarithm[:stop] + m*np.log(center)).sum(axis=1)
        checks = range(stop) if exhaustive else {0, j, j//2, max(0, stop-5), max(0, stop-22)}
        for start in checks:
            direct = _raw(r[start:stop], w[start:stop])
            assert abs(cost[start, stop] - direct) < 1e-12
    return cost


def _fixed(cost, cutoff, exhaustive=False):
    """Minimum for each exact number of groups, stopping after the first success."""
    n = len(cost) - 1
    previous = np.full(n+1, np.inf)
    previous[0] = 0.
    answers = []
    first = 0
    for k in range(1, n+1):
        previous = (previous[:, None] + cost).min(axis=0)
        value = previous[n]
        assert not answers or value <= answers[-1] + 1e-12
        answers.append(value)
        if not first and value <= cutoff:
            first = k
        if first and k >= 3 and not exhaustive:
            break
    if len(answers) == n:
        assert abs(answers[-1] - np.trace(cost, offset=1)) < 1e-12
    return np.array(answers), first


def _dwell(cost, minimum):
    """Allow short first and last segments, requiring full internal durations."""
    n = len(cost) - 1
    prefix = cost[0, :n].copy()
    prefix[0] = 0.
    for stop in range(minimum+1, n):
        valid = slice(1, stop-minimum+1)
        prefix[stop] = min(prefix[stop], (prefix[valid] + cost[valid, stop]).min())
    return min(prefix + cost[:n, n])


def _bounds(r, w, benchmark):
    n = len(r)
    assert n >= 3 and np.all(w.sum(axis=1) > 0)
    mean = (w*r).sum(axis=1) / w.sum(axis=1)
    ordered = np.argsort(mean, kind="stable")
    result = dict(n=n, benchmark=benchmark)
    for mode, ids in (("time", np.arange(n)), ("states", ordered)):
        c = _costs(r[ids], w[ids])
        reversed_ids = ids[::-1]
        backwards = _costs(r[reversed_ids], w[reversed_ids])
        np.testing.assert_allclose(c, backwards[::-1, ::-1].T, rtol=0, atol=1e-12)
        losses, k = _fixed(c, benchmark + TOL)
        reverse, k_reverse = _fixed(backwards, benchmark + TOL)
        assert k == k_reverse
        np.testing.assert_allclose(losses, reverse, rtol=0, atol=1e-12)
        result["k_" + mode] = k
        for i in range(3):
            result[mode + str(i+1)] = losses[i]
        free = np.trace(c, offset=1)
        if mode == "time":
            result["free"] = free
            for minimum in (5, 22):
                floor = _dwell(c, minimum)
                assert abs(floor - _dwell(backwards, minimum)) < 1e-12
                assert free - 1e-12 <= floor <= losses[1] + 1e-12
                result["min" + str(minimum)] = floor
        else:
            assert abs(free - result["free"]) < 1e-12
            assert all(losses[i] <= result[f"time{i+1}"] + 1e-12 for i in range(3))
    assert result["min5"] <= result["min22"] + 1e-12
    assert not result["k_time"] or 0 < result["k_states"] <= result["k_time"]
    return result


def _synthetic():
    rng = np.random.default_rng(2133)
    r = rng.lognormal(size=(9, 17))
    w = rng.uniform(size=r.shape)
    w[:, 2::3] = 0.
    w /= w.sum()
    for ix in (np.arange(9), np.argsort(np.average(r, weights=w, axis=1))):
        a, b = r[ix], w[ix]
        c = _costs(a, b, exhaustive=True)
        minima = []
        dwell = {2: np.inf, 5: np.inf, 22: np.inf}
        for k in range(1, 10):
            best = np.inf
            for cuts in combinations(range(1, 9), k-1):
                ends = (0, *cuts, 9)
                value = sum(_raw(a[i:j], b[i:j]) for i, j in zip(ends, ends[1:]))
                best = min(value, best)
                for d in dwell:
                    if all(j-i >= d for i, j in zip(cuts, cuts[1:])):
                        dwell[d] = min(dwell[d], value)
            minima.append(best)
        losses, k = _fixed(c, -1, exhaustive=True)
        assert k == 0
        np.testing.assert_allclose(losses, minima, rtol=0, atol=1e-12)
        for d in dwell:
            assert abs(_dwell(c, d) - dwell[d]) < 1e-12
    print("PASS 512 partitions with independent cell sums and endpoint exceptions")


def _forecasts(tag, mornings, label, params, lock):
    # This locked rule uses the 47 stage-one daily columns only. No intraday
    # archive is needed: the two optional U columns are dropped before scoring.
    versions = []
    beta = params[label + "_2142"][[0, 4, 21]]
    for alternate in (False, True):
        history = settlement.history(tag, alternate)
        data = [(d, rv, np.zeros(len(rv))) for d, rv in history]
        if alternate:
            base, raw = verify_features.make(data, mornings)
            design = verify_extend.extend(base, raw, 1, 0)
            log_shift = np.dot(design, beta.T)
        else:
            base, raw = inputs.make(data, mornings)
            design = extend.extend(base, raw, 1, 0)
            log_shift = np.einsum("tij,hj->tih", design, beta)
        versions.append(base[..., None] * np.exp(log_shift))
    for j, h in enumerate(HORIZONS):
        signed = lock[f"{label}_{h}"]["forecasts"]["2142"]
        assert bank.io.values_hash(versions[0][:, :, j]) == signed
    np.testing.assert_allclose(versions[1], versions[0], rtol=1e-10, atol=0)
    return versions[1]


def _calculate():
    lock = verify_effects._seal()
    db = bank.restore(Path(os.environ["GIBRID_CACHE"]))
    result = {}
    with np.load(ROOT / "result/parameters.npz", allow_pickle=False) as archive:
        for key, meta in bank.schedule().items():
            if meta["h"] != 1:
                continue
            tag, block = meta["tag"], meta["block"]
            label = f"{tag}_{block}"
            days = db[key]["s"]
            all_h = _forecasts(tag, days, label, archive, lock)
            for j, horizon in enumerate(HORIZONS):
                code = f"{label}_{horizon}"
                data = db[code]
                y, dates = data["y"], data["v"]
                assert bank.io.values_hash(y) == lock[code]["labels"]
                assert bank.io.values_hash(dates.astype("int64")) == lock[code]["dates"]
                np.testing.assert_array_equal(data["s"], days)
                valid = y > 0
                assert valid.sum(axis=0).min() > 0
                w = valid / (17 * valid.sum(axis=0))
                keep = valid.any(axis=1)
                ratios = np.divide(y, data["V"], out=np.ones_like(data["V"]), where=valid)
                benchmark = (w * (ratios - 1 - np.log(ratios))).sum(axis=(1, 2)).min()
                forecast = all_h[:, :, j]
                normalized = forecast / np.exp(np.mean(np.log(forecast), axis=1, keepdims=True))
                modes = []
                for mode, profile in (("absolute", normalized), ("relative", forecast)):
                    ratio = np.divide(y, profile, out=np.ones_like(y), where=valid)
                    row = _bounds(ratio[keep], w[keep], benchmark)
                    result[tag, block, str(horizon), mode] = row
                    modes.append(row["free"])
                assert abs(modes[0] - modes[1]) < 1e-12
    assert len(result) == 108
    return result


def main():
    if not __debug__:
        raise RuntimeError("signature verification requires assertions")
    _synthetic()
    result = _calculate()
    with (ROOT / "regime.csv").open(newline="", encoding="utf-8") as file:
        seen = set()
        worst = 0.
        for row in csv.DictReader(file):
            key = tuple(row.pop(k) for k in ("branch", "block", "h", "mode"))
            assert key not in seen and row.keys() == result[key].keys(), key
            seen.add(key)
            for name, value in result[key].items():
                if name in ("n", "k_time", "k_states"):
                    assert int(row[name]) == value, (key, name, value, row[name])
                else:
                    error = abs(float(row[name]) - value)
                    assert error < 1e-11, (key, name, value, row[name])
                    worst = max(worst, error)
    assert seen == result.keys()
    print(f"PASS 54 locked blocks, 108 regimes and time reversals, maximum QLIKE error {worst:.4g}")
    for key, value in result.items():
        if "Q" not in key[1]:
            print(*key, "k", value["k_time"], value["k_states"], "min5/min22 gaps",
                  *(round(value[k] - value["benchmark"], 6) for k in ("min5", "min22")))


if __name__ == "__main__":
    main()
