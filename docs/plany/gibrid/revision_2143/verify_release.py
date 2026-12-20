"""Приёмка сводок DEV 2144–2153. Без моделей, пересчёта прогнозов и доступа к рынку.

Число изменений и дневные экстремумы проверяются по доступным тождествам
и границам. Восстановление исходов по дням и случайных выборок требует
повторного выпуска, это отдельная проверка.
"""
import csv
import io
import json
import re
from collections import Counter
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from ..fundamental_2133.audit import (
    BASES, BLOCKS, EPS, LENGTHS, MAIN, QUARTERS, YEARS, check, close, controls,
    grid, outcomes, personal, read, signed,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "result"
PREVIOUS = HERE.parent / "fundamental_2133/result"
PRIOR = "384a08bbff4c313e1393fb10485e0d1c4dc182a20a441c8afd95b5c2e3fbe6f0"
BASE = "08571bccb8d4011b48693b07cc80613806e0f9dbb7987c82d4626cf37d92901a"
IDS = (2144, 2145, 2146, 2147, 2149, 2151, 2152, 2153)
EXCLUDED = (2148, 2150)
BEFORE, AFTER = 303761, 304193
KEYS = sorted(f"{b}_{t}_{h}" for b, t in BLOCKS for h in MAIN)
TABLES = ("ledger", "decision", "diagnostics", "tasks", "stress")
FILES = {"INTENT.json", "TRAIN.json", "LOCK.json", "EXPOSURE.jsonl", "parameters.npz"}
FILES.update(name+".csv" for name in TABLES)
LIMITS = {"limits": "92c4c848034f039085135e7d5f07417ef09827a9954e07fa565a0a3c570b697d",
          "capacity": "31e12c03ce2c3f6a290b9693245db00fbdee871df3b42a6f08ecae6b08438eca",
          "floor": "d8a5ca925410fa5514a5fe46a3730aebd7a18ceb6a7fc9dbe31e22aa580dd3d6"}


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def receipt():
    path = OUT / "RECEIPT.json"
    check(OUT.is_dir() and not OUT.is_symlink() and path.is_file() and not path.is_symlink(), "no receipt")
    rc = parse(path.read_bytes())
    check(rc["completed"] is True and rc["final_admission"] is False and rc["panels"] == 0, "DEV only")
    check(set(rc["outputs"]) == FILES and {p.name for p in OUT.iterdir()} == FILES | {path.name}, "manifest")
    check((rc["counter_before"], rc["counter_after"], rc["evaluated"], rc["main"], rc["auxiliary"],
           rc["distinct54"]) == (BEFORE, AFTER, 432, 432, 0, 8), "counts")
    check(0 <= rc["max_metric"] <= 1e-11, "metric error")
    for name in FILES:
        signed(OUT / name, rc["outputs"][name])
    intent = parse(signed(OUT / "INTENT.json", rc["outputs"]["INTENT.json"]))
    check(intent["prior"] == PRIOR and intent["before"] == BEFORE and intent["scope"] == "DEV54"
          and tuple(intent["numbers"]) == IDS and tuple(intent["excluded"]) == EXCLUDED, "intent")
    required = {"MECHANISM.md", "RELEASE.md", "issue.py", "laws.py", "verify_laws.py", "verify_transfer.py",
                "frontier.py", "verify_limits.py", "../fundamental_2133/result/INTENT.json"}
    check(required <= intent["code"].keys(), "missing source")
    for name, digest in intent["code"].items():
        src = (HERE / name).resolve()
        check(src.parent in (HERE, PREVIOUS, PREVIOUS.parent) and src.suffix in {".json", ".md", ".py", ".csv"},
              "unexpected path", name)
        signed(src, digest)
    return rc


def record_chains(seen, lock, ids):
    for k in KEYS:
        items = lock[k]["forecasts"]
        check(set(items) == set(map(str, ids)) and
              all(re.fullmatch("[0-9a-f]{64}", s) for s in items.values()), "hash grid", k)
    for m in ids:
        chain = tuple(lock[k]["forecasts"][str(m)] for k in KEYS)
        check(chain not in seen, "duplicate 54", m, seen.get(chain))
        seen[chain] = m


def predecessors():
    prior = parse(signed(PREVIOUS / "RECEIPT.json", PRIOR))
    check(prior["completed"] is True and prior["counter_after"] == BEFORE, "previous")
    seals = prior["outputs"]
    gold = parse(signed(PREVIOUS / "LOCK.json", seals["LOCK.json"]))
    old_train = parse(signed(PREVIOUS / "TRAIN.json", seals["TRAIN.json"]))
    folders = [(HERE.parent / "series_844_883/results", range(844, 884))]
    for first, count in ((884, 5), (1134, 10), (1634, 10)):
        for wave in range(count):
            start = first + 50*wave
            folders.append((HERE.parent / f"waves_{first}/results{wave+1}", range(start, start+50)))
    folders.append((PREVIOUS, range(2134, 2144)))
    seen = {}
    digest = PRIOR
    for folder, ids in reversed(folders):
        rc = parse(signed(folder / "RECEIPT.json", digest))
        prefix = ids.start == 844
        name = "FORECAST_LOCK.json" if prefix else "LOCK.json"
        lock = parse(signed(folder / name, rc["outputs"][name]))
        check(rc["completed"] is True and all(lock[k]["labels"] == gold[k]["labels"] for k in KEYS),
              "archive mask", folder)
        record_chains(seen, lock, ids)
        name = "RUN_INTENT.json" if prefix else "INTENT.json"
        digest = parse(signed(folder / name, rc["outputs"][name]))["prior"]
    check(len(seen) == 1300 and digest == BASE, "archive")
    return gold, old_train, seen, seals


def exposure(rc, gold, seen):
    ix = rc["outputs"]
    lock = parse(signed(OUT / "LOCK.json", ix["LOCK.json"]))
    check(sorted(lock) == KEYS, "lock grid")
    record_chains(seen, lock, IDS)
    lines = signed(OUT / "EXPOSURE.jsonl", ix["EXPOSURE.jsonl"]).splitlines()
    used = set()
    for block, raw in enumerate(lines, 1):
        row = parse(raw)
        k = row.pop("key")
        check(k not in used and row.pop("count") == BEFORE+8*block, "counter", k)
        used.add(k)
        check(set(row) == {"forecasts", "dates", "labels"} and row == lock[k]
              and all(row[f] == gold[k][f] for f in ("labels", "dates")), "lock mismatch", k)
    check(sorted(used) == KEYS and BEFORE+8*len(lines) == AFTER and len(seen) == 1308, "coverage")
    for quarter, h in product(QUARTERS["full"], MAIN):
        check(lock[f"full_{quarter}_{h}"] == lock[f"T2019_{quarter}_{h}"], "shared history", quarter, h)


def training(rc, old):
    ix = rc["outputs"]
    current = parse(signed(OUT / "TRAIN.json", ix["TRAIN.json"]))
    check(set(current) == {f"{b}_{t}" for b, t in BLOCKS}, "training grid")
    for k, row in current.items():
        t = k.split("_")[1]
        cut = date(int(t[:4]), 3*int(t[-1])-2 if "Q" in t else 1, 1)
        check(row["cut"] == cut.isoformat() and row["latest"] == old[k]["latest"]
              and date.fromisoformat(row["latest"]) < cut and row["pairs"] == old[k]["n_train"] > 0, k)
    for field, cap in (("max_pred", 1e-10), ("max_coef", 1e-9)):
        errors = [r[field] for r in current.values()]
        check(all(0 <= v < cap for v in errors) and max(errors) == rc[field], field)
    # Отдельно проверяем только сохранённые коэффициенты трёх вмешательств.
    content = signed(OUT / "parameters.npz", ix["parameters.npz"])
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        expected = {f"{k}_{n}" for k in current for n in IDS[:3]}
        check(set(archive.files) == expected and len(archive.files) == 54, "parameters grid")
        for key in expected:
            a = archive[key]
            check(a.shape == (22, 47) and np.isfinite(a).all(), "parameters", key)


def tables(ix, old, names):
    def source(name):
        filename = name + ".csv"
        current = signed(OUT / filename, ix[filename])
        previous = signed(PREVIOUS / filename, old[filename])
        check(current.splitlines()[0] == previous.splitlines()[0], "schema", filename)
        return read(OUT, name, ix)

    def outer(*axes):
        return ((m, b, YEARS[b], h, *extra) for m, b, h, *extra in product(IDS, YEARS, MAIN, *axes))

    key = "round branch block h"
    full = ((m, b, t, h) for b, t in BLOCKS for m, h in product(IDS, MAIN))
    return (grid(source("ledger"), key, full),
            grid(source("decision"), "round branch h", product(IDS, YEARS, MAIN)),
            grid(source("diagnostics"), key, outer()),
            grid(source("tasks"), key+" ticker", outer(names)),
            grid(source("stress"), key+" base", outer(BASES)))


def limits(ref, rivals):
    def source(name):
        raw = signed(HERE / (name+".csv"), LIMITS[name])
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
            for f in ("h", "num", "active", "width", "possible", "quarters", "can", "forced"):
                if f in r:
                    r[f] = int(r[f])
            for f in ("qlike_gap", "mae_gap", "rmse_gap", "floor", "benchmark", "gap"):
                if f in r:
                    r[f] = float(r[f])
            yield r

    all_ids = range(2144, 2154)
    boxes = grid(source("limits"), "num branch block h",
                 ((m, b, t, h) for b, t in BLOCKS for m, h in product(all_ids, MAIN)))
    capacity = grid(source("capacity"), "num branch h", product(all_ids, YEARS, MAIN))
    for k, r in boxes.items():
        possible = (r["qlike_gap"] <= 1e-9 and r["rmse_gap"] <= 1e-13
                    and r["mae_gap"] <= 1e-13 and r["active"] >= 9)
        check(r["possible"] == possible and 0 <= r["active"] <= 17, "bound", k)
    for (m, b, h), r in capacity.items():
        end = boxes[m, b, YEARS[b], h]
        count = sum(boxes[m, b, t, h]["possible"] for t in QUARTERS[b])
        can = end["possible"] and end["width"] >= 9 and 4*count >= 3*len(QUARTERS[b])
        check(all(r[f] == x for f, x in end.items()) and r["quarters"] == count
              and r["can"] == can, "capacity", m, b, h)
    allowed = tuple(m for m in all_ids if all(capacity[m, b, h]["can"] for b, h in product(YEARS, MAIN)))
    check(allowed == IDS, "allowed", allowed)
    floor = grid(source("floor"), "num branch block h",
                 product(EXCLUDED, YEARS, QUARTERS["full"], [22]))
    for (m, b, t, h), r in floor.items():
        close(r["benchmark"], min(ref[b, t, h, p]["loss"] for p in rivals), "benchmark")
        close(r["floor"] - r["benchmark"], r["gap"], "floor", m, b, t)
        if b == "full" and t in ("2015Q1", "2015Q2"):
            check(r["gap"] > EPS and r["forced"] > 0, "exclusion", m, t)
    return boxes


def bounds(ledger, ref, wins, boxes):
    for k, r in ledger.items():
        box = boxes[k]
        origin = ref[k[1:] + ("B",)]
        check(r["n"] == origin["n"] and r["zeros"] == origin["zeros"], "mask", k)
        check(r["loss"] >= 0 and r["rmse"] >= r["mae"] >= 0, "metrics", k)
        check(r["gap"] >= box["qlike_gap"]-1e-9 and r["active"] <= box["active"]
              and wins[k] <= box["possible"], "realized vs bound", k)
        for f in ("rmse", "mae"):
            best = min(ref[k[1:] + (p,)][f] for p in BASES)
            check(r[f]-best >= box[f+"_gap"]-1e-13, k, f)


def simultaneous(stress):
    # max100 — старое имя колонки. Одновременно сравниваются 8 × 2 ряда.
    for b, h, length in product(YEARS, MAIN, LENGTHS):
        group = [stress[m, b, YEARS[b], h, p] for m, p in product(IDS, BASES)]
        for r in group:
            scale, point, joint, six = [r[f"{f}_{length}"] for f in ("se", "point", "max100", "six")]
            check(scale >= 0 and point + EPS >= r["delta"] and joint + EPS >= point
                  and six + EPS >= joint, "interval", b, h, length)
        se = "se_" + str(length)
        anchor = max(group, key=lambda x: x[se])
        for field in (f"max100_{length}", f"six_{length}"):
            factor = (anchor[field]-anchor["delta"])/anchor[se] if anchor[se] else 0
            for r in group:
                close(r[field], r["delta"]+r[se]*factor, "simultaneous", b, h, field)


def decisions(rc, ledger, decision, diagnostics, tasks, stress, per, rivals, names, wins, boxes):
    passed = Counter()
    for (m, b, h), d in decision.items():
        k = m, b, YEARS[b], h
        n, ninth = personal(k, ledger[k], tasks, diagnostics[k], stress, per, rivals, names)
        check(n <= boxes[k]["width"], "breadth bound", k)
        count = sum(wins[m, b, t, h] for t in QUARTERS[b])
        total = len(QUARTERS[b])
        ok = wins[k] and ninth < -EPS and 4*count >= 3*total
        actual = tuple(d[f] for f in ("quarters", "total", "outer", "breadth", "passed"))
        check(actual == (count, total, wins[k], n, ok), "admission", k, actual)
        passed[m] += int(ok)
    check(sum(passed.values()) == rc["passed"] and rc["eligible"] == [m for m in IDS if passed[m] == 6],
          "six decisions", passed)
    simultaneous(stress)


def main():
    rc = receipt()
    gold, train, seen, seals = predecessors()
    exposure(rc, gold, seen)
    training(rc, train)
    ref, per, rivals, names = controls()
    boxes = limits(ref, rivals)
    ledger, decision, diag, tasks, stress = tables(rc["outputs"], seals, names)
    wins = outcomes(ledger, ref, rivals)
    bounds(ledger, ref, wins, boxes)
    decisions(rc, ledger, decision, diag, tasks, stress, per, rivals, names, wins, boxes)
    print("PASS DEV 303761 → 304193, 54 × 8, 1300 + 8 distinct, 2148 and 2150 excluded")
    print(f"ledger 432, diagnostics 48, tasks 816, decision 48, stress 96. "
          f"Passed {rc['passed']}/48, all six {rc['eligible']}")


if __name__ == "__main__":
    main()
