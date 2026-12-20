"""Independent attribution of the already locked DEV forecasts. No model fitting."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from ..waves_1634 import bank
from . import extend, inputs, verify_extend, verify_features, verify_path


ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "result"
RECEIPT = "384a08bbff4c313e1393fb10485e0d1c4dc182a20a441c8afd95b5c2e3fbe6f0"
HORIZONS = (1, 5, 22)
GROUPS = ("unknown", "quiet", "ongoing", "return", "start")


def _seal():
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = RESULT / "RECEIPT.json"
    assert digest(receipt) == RECEIPT
    meta = json.loads(receipt.read_text())
    assert meta["completed"] and meta["panels"] == 0 and meta["evaluated"] == 3960
    for name in ("LOCK.json", "parameters.npz", "INTENT.json"):
        assert digest(RESULT / name) == meta["outputs"][name]
    for name, value in json.loads((RESULT / "INTENT.json").read_text())["code"].items():
        assert digest(ROOT / name) == value, name
    return json.loads((RESULT / "LOCK.json").read_text())


def _closures(history):
    """Classify each close using the positive values among its own 22 predecessors."""
    result = []
    for dates, rv, _ in history:
        state = np.full(len(rv), -1, dtype=int)
        for i in range(22, len(rv)):
            previous = rv[i-22:i]
            use = previous[previous > 0]
            if rv[i] > 0 and len(use):
                state[i] = int(rv[i] / (math.fsum(use) / len(use)) > 2 + 1e-10)
        result.append((dates, state))
    return result


def _ages(closures, mornings):
    ages = np.zeros((len(mornings), 17), dtype=int)
    for i, (dates, state) in enumerate(closures):
        before = np.searchsorted(dates, mornings, side="left")
        assert before.min() >= 3
        recent = state[before[:, None] - np.array([1, 2, 3])]
        ages[:, i] = np.logical_and.accumulate(recent == 1, axis=1).sum(axis=1)
    return ages


def _target(closures, mornings, due, valid):
    """Walk every personal close after issuance up to and including the target."""
    groups = np.full(valid.shape, "unknown", dtype="<U7")
    for i, (days, status) in enumerate(closures):
        for t in np.flatnonzero(valid[:, i]):
            first = days.searchsorted(mornings[t]) - 1
            last = days.searchsorted(due[t, i])
            assert days[first] < mornings[t] and days[last] == due[t, i]
            path = status[first:last+1]
            if np.any(path < 0):
                continue
            if path[-1] == 0:
                groups[t, i] = "quiet"
            elif path[0] == 0:
                groups[t, i] = "start"
            elif path.all():
                groups[t, i] = "ongoing"
            else:
                groups[t, i] = "return"
    return groups


def _replay(key, primary, independent, coefficients, lock):
    """Check primary bytes first. Use the independent path for every calculation."""
    base, x = primary
    b, z = independent
    predictions = {}
    worst = 0.
    rounds = (2142,) if "Q" in key else (2134, 2136, 2142, 2143)
    for number in rounds:
        coef = coefficients[f"{key}_{number}"][[0, 4, 21]]
        first = extend.extend(base, x, 1, number % 2)
        other = verify_extend.extend(b, z, 1, number % 2)
        signed = base[..., None] * np.exp(np.einsum("tij,hj->tih", first, coef))
        forecast = b[..., None] * np.exp(np.dot(other, coef.T))
        for i, h in enumerate(HORIZONS):
            expected = lock[f"{key}_{h}"]["forecasts"][str(number)]
            assert bank.io.values_hash(signed[:, :, i]) == expected, (key, h, number)
        assert np.all(forecast > 0)
        worst = max(worst, np.max(np.abs(forecast/signed - 1)))
        assert worst < 1e-10
        predictions[number] = forecast
    return predictions, worst


def _loss(y, prediction):
    ratio = np.divide(y, prediction, out=np.ones_like(prediction), where=y > 0)
    return (ratio - 1) - np.log(ratio)


def _channels(year, h, ages, groups, y, outputs, dyn):
    valid = y > 0
    weights = valid / (17 * valid.sum(axis=0))
    current = _loss(y, outputs[2142])
    fields = dict(loss=current, vs_direct=current-_loss(y, outputs[2134]),
                  vs_dyn=current-_loss(y, dyn), vs_neutral=current-_loss(y, outputs[2136]),
                  extra=_loss(y, outputs[2143])-current)
    for axis, keys, values in (("age", range(4), ages), ("target", GROUPS, groups)):
        taken = np.zeros_like(y, dtype=int)
        for name in keys:
            mask = valid & (values == name)
            taken += mask
            row = {k: math.fsum((v * weights)[mask]) for k, v in fields.items()}
            yield (year, str(h), axis, str(name)), dict(
                cells=int(mask.sum()), mass=math.fsum(weights[mask]), **row)
        np.testing.assert_array_equal(taken, valid)


def _areas(tag, block, h, ages, y, prediction, controls):
    valid = y > 0
    n = valid.sum(axis=0)
    assert n.min() > 0
    by_name = _loss(y, controls).sum(axis=1) / n
    individual = by_name.min(axis=0)
    benchmark = by_name.mean(axis=1).min()
    scale_controls = controls[[bank.N.index(rule) for rule in ("XP", "L_J")]]
    errors = np.where(valid, scale_controls - y, 0.)
    rmse_floor = np.sqrt((errors**2).sum(axis=1) / n).mean(axis=1).min()
    mae_floor = (np.abs(errors).sum(axis=1) / n).mean(axis=1).min()
    own = ages > 0
    recent = ages == 1
    peer = np.column_stack([np.delete(recent, i, 1).any(axis=1) for i in range(17)])
    scopes = dict(sustained=ages >= 2, self=own, peer=peer, either=own | peer,
                  neither=~(own | peer))
    q = _loss(y, prediction)
    for scope, selected in scopes.items():
        # Perfect forecasts on the selected cells contribute zero. Only the
        # complement enters each numerator, with the original counts intact.
        keep = valid & ~selected
        minimum = (q * keep).sum(axis=0) / n
        error = np.where(keep, prediction - y, 0.)
        gap = minimum.mean() - benchmark
        rmse = np.sqrt((error**2).sum(axis=0) / n).mean() - rmse_floor
        mae = (np.abs(error).sum(axis=0) / n).mean() - mae_floor
        width = int((individual - minimum > 1e-12).sum())
        possible = int(gap < -1e-12 and rmse <= 0 and mae <= 0)
        yield (tag, block, str(h), scope), dict(
            mass=((valid & selected).sum(axis=0) / n).mean(), width=width,
            gap=gap, rmse=rmse, mae=mae, possible=possible)


def _limits(areas):
    for (tag, block, h, scope), row in areas.items():
        if "Q" in block:
            continue
        quarters = [r["possible"] for (t, b, j, s), r in areas.items()
                    if (t, j, s) == (tag, h, scope) and "Q" in b]
        assert len(quarters) == (4 if tag == "full" else 12)
        can = int(row["possible"] and row["width"] >= 9 and sum(quarters) >= 3*len(quarters)//4)
        yield (tag, h, scope), dict(row, block=block, quarters=sum(quarters), can=can)


def _compare(name, columns, results):
    worst = 0.
    seen = set()
    with (ROOT / name).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = tuple(row.pop(c) for c in columns)
            assert key not in seen and key in results, (name, key)
            seen.add(key)
            check = results[key]
            assert row.keys() == check.keys()
            for col, value in check.items():
                if isinstance(value, (int, str)):
                    assert str(value) == row[col], (name, key, col, value, row[col])
                else:
                    error = abs(float(row[col]) - value)
                    assert error < 1e-12, (name, key, col, value, row[col])
                    worst = max(worst, error)
    assert seen == results.keys()
    print(f"PASS {name} {len(seen)} rows, max absolute error {worst:.4g}")


def main():
    if not __debug__:
        raise RuntimeError("signature verification requires assertions")
    lock = _seal()
    db = bank.restore(Path(os.environ["GIBRID_CACHE"]))
    schedule = bank.schedule()
    areas, channels = {}, {}
    max_error = 0.
    with np.load(RESULT / "parameters.npz", allow_pickle=False) as archive:
        for tag in ("full", "T2019"):
            primary, independent = inputs.histories(tag)
            closures = _closures(independent)
            for key, meta in schedule.items():
                if meta["tag"] != tag or meta["h"] != 1:
                    continue
                block = meta["block"]
                label = f"{tag}_{block}"
                mornings = db[key]["s"]
                first = inputs.make(primary, mornings)
                second = verify_features.make(independent, mornings)
                outputs, error = _replay(label, first, second, archive, lock)
                max_error = max(max_error, error)
                ages = _ages(closures, mornings)
                markers = second[1][:, :, 7:10] > 0
                np.testing.assert_array_equal(ages, (markers * np.arange(1, 4)).sum(axis=2))
                history = [(d, v) for d, v, _ in independent]
                values, dates = verify_path.targets(history, mornings, meta["end"])
                for j, h in enumerate(HORIZONS):
                    code = f"{label}_{h}"
                    rec = db[code]
                    assert bank.io.values_hash(rec["y"]) == lock[code]["labels"]
                    assert bank.io.values_hash(rec["v"].astype("int64")) == lock[code]["dates"]
                    np.testing.assert_array_equal(rec["s"], mornings)
                    np.testing.assert_array_equal(rec["v"], dates[:, :, h-1])
                    y = values[:, :, h-1]
                    np.testing.assert_array_equal(y > 0, rec["y"] > 0)
                    np.testing.assert_allclose(y, np.nan_to_num(rec["y"]), rtol=1e-10, atol=1e-14)
                    predictions = {i: p[:, :, j] for i, p in outputs.items()}
                    areas.update(_areas(tag, block, h, ages, y, predictions[2142], rec["V"]))
                    if "Q" not in block:
                        groups = _target(closures, mornings, rec["v"], y > 0)
                        dyn = rec["V"][bank.N.index("DYN842_J")]
                        channels.update(_channels(block, h, ages, groups, y, predictions, dyn))
    limits = dict(_limits(areas))
    assert (len(channels), len(areas), len(limits)) == (54, 270, 30)
    print(f"PASS 72 locked forecasts, 54 labels and date masks, max relative forecast error {max_error:.4g}")
    _compare("channels.csv", ("year", "h", "axis", "group"), channels)
    _compare("areas.csv", ("branch", "block", "h", "scope"), areas)
    _compare("area_limits.csv", ("branch", "h", "scope"), limits)


if __name__ == "__main__":
    main()
