"""Independent attribution of the time and scale of two signed DEV forecasts."""

import csv
import math
import os
from pathlib import Path

import numpy as np

from ..fundamental_2133 import extend, inputs, verify_effects, verify_extend, verify_features
from ..waves_1634 import bank, settlement


ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 5, 22)
KEY = ("year", "h", "test", "base")


def _replay(tag, year, mornings, archive, lock):
    """Reconstruct only the two daily models. U does not enter either design."""
    data = []
    for secondary in (False, True):
        history = settlement.history(tag, secondary)
        assert all(d[-1] <= np.datetime64(f"{year}-12-31") for d, _ in history)
        daily = [(d, rv, np.zeros(len(rv))) for d, rv in history]
        builder = verify_features if secondary else inputs
        expansion = verify_extend if secondary else extend
        baseline, raw = builder.make(daily, mornings)
        data.append((baseline, expansion.extend(baseline, raw, 1, 0)))
    (b, x), (alt_b, alt_x) = data
    result = {}
    for rule in ("2142", "2134"):
        coefficients = archive[f"{tag}_{year}_{rule}"][[0, 4, 21]]
        signed = b[..., None] * np.exp(np.einsum("tij,hj->tih", x, coefficients))
        recovered = alt_b[..., None] * np.exp(np.dot(alt_x, coefficients.T))
        np.testing.assert_allclose(signed, recovered, rtol=1e-10, atol=0)
        for i, h in enumerate(HORIZONS):
            seal = lock[f"{tag}_{year}_{h}"]["forecasts"][rule]
            assert bank.io.values_hash(signed[:, :, i]) == seal
        # Preserve the signed bytes for exact ties in rank comparisons.
        result[rule] = signed
    return result


def _q(ratio):
    return (ratio - 1.) - np.log(ratio)


def _tail_gain(y, anchor, base, test, k):
    # For the tangent extension of -log below k, the forecast-dependent
    # part of D(x,f) is log(max(f,k)) + x/max(f,k), up to a constant.
    x = y / anchor
    a = np.maximum(base / anchor, k)
    b = np.maximum(test / anchor, k)
    return np.mean(np.log(a/b) + x * (1/a - 1/b))


def _one(y, anchor, base, test):
    """One name, after applying the horizon-specific mask to all rows."""
    r = y / base
    multiplier = base / test
    u = 1 - multiplier
    gain = _q(r) - _q(y / test)
    tail = y > 2 * anchor
    mean_u = u.mean()
    mean_log = np.log(multiplier).mean()
    mechanical = r.mean() * mean_u + math.log1p(-mean_u)
    dispersion = math.log1p(-mean_u) - mean_log
    timing = np.mean((r - r.mean()) * (u - mean_u))
    assert dispersion >= -1e-13
    assert abs(gain.mean() - (mechanical - dispersion + timing)) < 1e-12
    result = dict(gain=gain.mean(), mechanical=mechanical, dispersion=dispersion,
                  timing=timing, tail=gain[tail].sum()/len(gain),
                  tail_shuffle=(r[tail].sum()*mean_u + tail.sum()*mean_log)/len(gain),
                  other=gain[~tail].sum()/len(gain), tw1=_tail_gain(y, anchor, base, test, 1),
                  tw2=_tail_gain(y, anchor, base, test, 2))
    if tail.any() and not tail.all():
        positive, negative = u[tail, None], u[None, ~tail]
        result["auc"] = ((positive > negative).mean() + .5 * (positive == negative).mean())
    return result


def _names(y, anchor, base, test):
    values = []
    assert (y > 0).any(axis=0).all() and y.shape[1] == 17
    for i, valid in enumerate((y > 0).T):
        values.append(_one(*(x[valid, i] for x in (y, anchor, base, test))))
    result = {k: math.fsum(v[k] for v in values) / 17 for k in values[0] if k != "auc"}
    auc = [v["auc"] for v in values if "auc" in v]
    assert auc
    result["auc"] = math.fsum(auc) / len(auc)
    assert abs(result["tail"] + result["other"] - result["gain"]) < 1e-12
    return result, len(auc)


def _synthetic():
    y = np.array([.5, 1., 2., 2.1, 2.5, 4.])
    anchor = np.ones_like(y)
    base = np.array([.8, 1.1, 1., 2., 3., 1.])
    test = base * np.array([1., .5, 2., 1., 2., 2.])
    row = _one(y, anchor, base, test)
    # All ordered circular shifts average each relative change over every date.
    ratio = y / base
    shuffled = [_q(ratio) - _q(ratio * np.roll(base / test, i)) for i in range(len(y))]
    assert abs(np.mean(np.asarray(shuffled) * (y > 2)) - row["tail_shuffle"]) < 1e-14
    assert abs(np.mean(shuffled) - (row["mechanical"] - row["dispersion"])) < 1e-14
    for k in (1, 2):
        def loss(f):
            def generator(value):
                return np.where(value >= k, -np.log(value), -math.log(k) - (value-k)/k)
            return generator(y) - generator(f) + (y-f) / np.maximum(f, k)
        assert abs(np.mean(loss(base) - loss(test)) - row[f"tw{k}"]) < 1e-14
    tied = _one(y, anchor, base, base)
    assert tied["auc"] == .5 and all(v == 0 for k, v in tied.items() if k != "auc")
    assert "auc" not in _one(y[:3], anchor[:3], base[:3], test[:3])


def _calculate():
    lock = verify_effects._seal()
    db = bank.restore(Path(os.environ["GIBRID_CACHE"]))
    result, counts = {}, []
    with np.load(verify_effects.RESULT / "parameters.npz", allow_pickle=False) as archive:
        for tag, year in (("full", "2016"), ("T2019", "2018")):
            mornings = db[f"{tag}_{year}_1"]["s"]
            forecasts = _replay(tag, year, mornings, archive, lock)
            for i, horizon in enumerate(HORIZONS):
                key = f"{tag}_{year}_{horizon}"
                data = db[key]
                y = data["y"]
                assert bank.io.values_hash(y) == lock[key]["labels"]
                assert bank.io.values_hash(data["v"].astype("int64")) == lock[key]["dates"]
                np.testing.assert_array_equal(mornings, data["s"])
                anchor = data["V"][bank.N.index("L_J")]
                controls = {"L_J": anchor, "1281": data["K"], "1445": data["J"],
                            "DYN842_D": data["V"][bank.N.index("DYN842_D")],
                            "DYN842_J": data["V"][bank.N.index("DYN842_J")]}
                for test in ("2134", "2142"):
                    if test == "2142":
                        controls["2134"] = forecasts["2134"][:, :, i]
                    for base, reference in controls.items():
                        row, count = _names(y, anchor, reference, forecasts[test][:, :, i])
                        result[year, str(horizon), test, base] = row
                        counts.append(count)
    assert len(result) == 66
    print(f"PASS 12 signed forecasts, 6 masks, 66 decompositions, AUC over {min(counts)}..{max(counts)} names")
    return result


def main():
    if not __debug__:
        raise RuntimeError("signature verification requires assertions")
    _synthetic()
    result = _calculate()
    seen = set()
    worst = 0.
    with (ROOT / "timing.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = tuple(row.pop(k) for k in KEY)
            assert key not in seen and row.keys() == result[key].keys(), key
            seen.add(key)
            for field, expected in result[key].items():
                error = abs(float(row[field]) - expected)
                assert error < 1e-12, (key, field, row[field], expected)
                worst = max(worst, error)
    assert seen == result.keys()
    print(f"PASS timing.csv {len(seen)} rows, maximum absolute difference {worst:.4g}")


if __name__ == "__main__":
    main()
