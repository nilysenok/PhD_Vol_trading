"""Evaluate the fixed 40 procedures against the 25 registered controls."""
import csv
import json
import os
from collections import defaultdict

import numpy as np

from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import NAMES
from models_v2.gl3v.gibrid.dynamic_joint_a.quality842 import RULES
from models_v2.gl3v.gibrid.options_quality_io841 import values_hash
from models_v2.gl3v.gibrid.screen591 import metrics
from . import verify

CONTROLS = tuple(r for r in RULES if r != "B")
METRICS = ("loss", "rmse", "mae")
EPS = 1e-12


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls(old):
    ledger, personal = defaultdict(dict), defaultdict(dict)
    with (old / "ledger.csv").open() as stream:
        for r in csv.DictReader(stream):
            k = "_".join(r[f] for f in ("branch", "block", "h"))
            ledger[k][r["rule"]] = [float(r[m]) for m in METRICS]
    with (old / "groups.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["axis"] == "ticker":
                k = "_".join(r[f] for f in ("branch", "block", "h"))
                personal[k][r["rule"], r["key"]] = float(r["dq"])
    check(len(ledger) == 54 and len(personal) == 6 and len(CONTROLS) == 25, "CONTROLS")
    for k, table in ledger.items():
        check(set(table) == set(RULES), "MISSING_RULE")
        if k in personal:
            for rule in RULES:
                total = sum(personal[k][rule, name] for name in NAMES)
                check(abs(total - (table[rule][0] - table["B"][0])) < 1e-11, "NAME_TOTAL")
    return ledger, personal


def differences(a, b):
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "METRIC_SHAPE")
    absolute = np.abs(a - b)
    relative = absolute / np.maximum(np.abs(a), np.finfo(float).tiny)
    check(max(absolute.max(), relative.max()) <= 1e-11, ("METRIC_REPLAY", absolute.max(), relative.max()))
    return float(absolute.max()), float(relative.max())


def profile(y, base, pred, q, original, v, w):
    valid = y > 0
    ratio = y / base
    delta = (q - original) * w
    dates, idx = np.unique(v[valid], return_inverse=True)
    by_day = np.bincount(idx.ravel(), weights=delta[valid])
    by_name = delta.sum(0)
    # Exact QLIKE decomposition by issue date, retaining original M17 weights.
    mass = w.sum(1)
    take = mass > 0
    level = []
    for f in (base, pred):
        mean = (np.where(valid, y / f, 0) * w).sum(1)[take] / mass[take]
        level.append(np.dot(mass[take], mean - 1 - np.log(mean)))
    scale = level[1] - level[0]
    cost = delta[(ratio <= 1) & (pred > base) & valid].sum()
    common = delta[(ratio <= 1) & valid].sum()
    middle = delta[(ratio > 1) & (ratio <= 2)].sum()
    tail = delta[ratio > 2].sum()
    check(abs(common + middle + tail - delta.sum()) < 1e-11, "PARTITION")
    return dict(level=scale, profile=delta.sum()-scale, over_cost=cost,
                low=common, middle=middle, tail=tail,
                days=len(dates), better_days=int((by_day < 0).sum()),
                best_day=str(dates[by_day.argmin()]), best_delta=by_day.min(),
                worst_day=str(dates[by_day.argmax()]), worst_delta=by_day.max(),
                rest5=delta.sum()-np.sort(by_day)[:5].sum(),
                best_name=NAMES[by_name.argmin()], worst_name=NAMES[by_name.argmax()],
                rest3_names=delta.sum()-np.sort(by_name)[:3].sum())


def block(key, packet, old, personal, ledger, tasks, diagnostics):
    tag, period, h = key.split("_")
    x, y, v, pred, independent, prior = packet
    valid = y > 0
    n = valid.sum(0)
    w = valid / (17 * n)
    base = x["L_J"]
    current = verify.metrics(np.stack(list(x.values())), y)
    differences(np.array([old[k] for k in x]), current)
    replay = verify.metrics(independent, y)
    ref = metrics(y, base)[0]
    book = metrics(y, x["B"])[0]
    baseline = old["L_J"][0]
    cheapest = min(CONTROLS, key=lambda rule: old[rule][0])
    rmse, mae = np.minimum(old["XP"], old["L_J"])[1:]
    annual = "Q" not in period
    if annual:
        limits = np.array([min(personal[r, name] for r in CONTROLS) for name in NAMES])
    result = []
    for i, f in enumerate(pred):
        fields = dict(round=844+i, branch=tag, block=period, h=int(h))
        q, values = metrics(y, f)
        result.append([values[m] for m in METRICS])
        changed = np.abs(np.log(f / base)) > EPS
        active = int((changed.sum(0) >= 22).sum())
        win_q = values["loss"] + EPS < old[cheapest][0]
        win_r = values["rmse"] <= rmse
        win_m = values["mae"] <= mae
        delta = values["loss"] - baseline
        win = active >= 9 and win_q and win_r and win_m
        ledger.append(dict(**fields, **values, prior=float(prior[i]) if np.isfinite(prior[i]) else "",
                           changed=int(changed.sum()), issued=f.size, active=active, delta=delta,
                           best_control=cheapest, gap=values["loss"]-old[cheapest][0],
                           q_ok=int(win_q), rmse_ok=int(win_r), mae_ok=int(win_m), win=int(win)))
        if annual:
            dq = ((q - book)*w).sum(0)
            local = ((q - ref)*w).sum(0) * 17
            # 842 files store 1/17 contributions. Apply the registered margin to personal losses.
            better = 17 * (limits - dq) > EPS
            check(abs(local.mean() - delta) <= 1e-11, "PERSONAL")
            for j, name in enumerate(NAMES):
                tasks.append(dict(**fields, ticker=name, n=int(n[j]), delta=local[j],
                                  gap=17*(dq[j]-limits[j]), better=int(better[j])))
            diagnostics.append(dict(**fields, delta=delta, breadth=int(better.sum()),
                                    better_lj=int((local < 0).sum()),
                                    **profile(y, base, f, q, ref, v, w)))
    return differences(np.array(result), replay)


def verdict(ledger, diagnostics):
    groups = defaultdict(list)
    for r in ledger:
        groups[r["round"], r["branch"], r["h"]].append(r)
    decisions = []
    for d in diagnostics:
        key = d["round"], d["branch"], d["h"]
        rows = groups.pop(key)
        quarters = [r for r in rows if "Q" in r["block"]]
        outer, = (r for r in rows if "Q" not in r["block"])
        total = len(quarters)
        check(total == (4 if key[1] == "full" else 12), "QUARTERS")
        wins = sum(r["win"] for r in quarters)
        passed = 4*wins >= 3*total and outer["win"] and d["breadth"] >= 9
        decisions.append(dict(round=key[0], branch=key[1], h=key[2],
                              quarters=wins, total=total, outer=outer["win"], breadth=d["breadth"],
                              passed=int(passed)))
    check(not groups and len(decisions) == 240, "GRID")
    return decisions


def evaluate(packets, old, out):
    lock = json.loads((out / "FORECAST_LOCK.json").read_text())
    reference, personal = controls(old)
    check(packets.keys() == reference.keys() == lock.keys(), "INPUT_GRID")
    ledger, tasks, diagnostics, errors = [], [], [], []
    with (out / "EXPOSURE.jsonl").open("x") as stream:
        for key, packet in packets.items():
            r = lock[key]
            check(values_hash(packet[1]) == r["labels"] and
                  {str(i+844): values_hash(f) for i, f in enumerate(packet[3])} == r["forecasts"], "LOCK")
            line = dict(key=key, counter_after=229949+len(ledger)+40, rules=40,
                        labels=r["labels"], forecasts=r["forecasts"])
            stream.write(json.dumps(line, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            errors.append(block(key, packet, reference[key], personal.get(key), ledger, tasks, diagnostics))
    check(len(ledger) == 2160 and len(tasks) == 4080, "COVERAGE")
    decisions = verdict(ledger, diagnostics)
    for name, rows in (("ledger", ledger), ("tasks", tasks), ("diagnostics", diagnostics),
                       ("decision", decisions)):
        write(out / (name + ".csv"), rows)
    return dict(ledger=len(ledger), scores=3*len(ledger), personal=len(tasks),
                issued=sum(r["issued"] for r in ledger), evaluated=sum(int(r["n"]) for r in ledger),
                max_metric_abs=max(a for a, _ in errors), max_metric_rel=max(b for _, b in errors),
                max_forecast_abs=max(r["max_abs"] for r in lock.values()),
                max_forecast_rel=max(r["max_rel"] for r in lock.values()),
                passed=sum(r["passed"] for r in decisions),
                all6=[i for i in range(844, 884) if sum(r["passed"] for r in decisions if r["round"] == i) == 6])
