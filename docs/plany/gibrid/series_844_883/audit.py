"""Second decision path. Uses verify.py and immutable inputs, never model, run or score."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from models_v2.gl3v.gibrid import options_quality_io841 as reader
from . import verify

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
OLD = ROOT.parent / "deep_842/data_polish2"
REF = ROOT.parent / "prospective_842/CONFIG842_QUALITY.json"
ROUNDS = list(range(844, 884))
EPS = 1e-12


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, path)
    return json.loads(data) if path.suffix == ".json" else data


def material():
    q = checked(DATA / "RECEIPT.json", "5ce935564261da526dfe85eb9672bcd78d827caedf64c6107342bace47cf85d7")
    for name, digest in q["outputs"].items():
        checked(DATA / name, digest)
    intent = json.loads((DATA / "RUN_INTENT.json").read_text())
    for name, digest in intent["code"].items():
        checked(ROOT / name, digest)
    old = checked(OLD / "QUALITY_RECEIPT.json", intent["prior"])
    for name in ("ledger.csv", "groups.csv"):
        checked(OLD / name, old["outputs_sha256"][name])
    cfg = checked(REF, intent["config"])
    result = []
    for name in ("old_reference", "old_heads", "lineage"):
        item = cfg["metadata"][name]
        result.append(checked(ROOT.parents[3] / item["path"], item["sha256"]))
    locks = json.loads((DATA / "FORECAST_LOCK.json").read_text())
    lines = (DATA / "EXPOSURE.jsonl").read_text().splitlines()
    require(len(lines) == len(locks) == 54, "54 blocks")
    seen = set()
    for i, line in enumerate(lines, 1):
        r = json.loads(line)
        key = r["key"]
        require(key not in seen and r["forecasts"] == locks[key]["forecasts"]
                and set(map(int, r["forecasts"])) == set(ROUNDS), key)
        require(r["counter_after"] == old["counter_after"] + 40*i, "counter")
        seen.add(key)
    require(q["counter_after"] == old["counter_after"] + 2160, "counter end")
    return (*result, locks)


def index(path, columns, ticker_only=False):
    items = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if ticker_only and r["axis"] != "ticker":
                continue
            key = tuple(r[k] for k in columns.split())
            require(key not in items, key)
            items[key] = r
    return items


def verify_all():
    refs, heads, paths, locks = material()
    ledger = index(DATA / "ledger.csv", "branch block h round")
    tasks = index(DATA / "tasks.csv", "branch block h round ticker")
    diagnostics = index(DATA / "diagnostics.csv", "branch block h round")
    decisions = index(DATA / "decision.csv", "branch h round")
    old = index(OLD / "ledger.csv", "branch block h rule")
    names_old = index(OLD / "groups.csv", "branch block h rule key", True)
    controls = sorted(set(k[3] for k in old) - {"B"})
    require(len(controls) == 25, "controls")
    counts = Counter()
    wins, group_pass = defaultdict(int), Counter()
    for branch, year in (("T2019", 2018), ("full", 2016)):
        warm = [f"{yr}Q{q}" for yr in range(2015, year) for q in range(1, 5)]
        for h in ("22", "5", "1"):
            history = []
            for block in warm + [str(year)]:
                prefix = (branch, block, h)
                key = "_".join(prefix)
                names, s, y, x = reader.load(key, refs["arrays"][key], heads["arrays"][key],
                                             paths["records"][key], refs["old840_exposure"][key])
                require(reader.values_hash(y) == locks[key]["labels"], key)
                valid = y > 0
                annual = block == str(year)
                if history:
                    require(history[-1][1].max() < s.min(), key)
                if not annual:
                    months = s.astype("datetime64[M]").astype(int)
                    require(np.all(months // 3 == (int(block[:4])-1970)*4 + int(block[-1])-1), key)
                f = verify.forecast(x, s, int(h), history)
                metrics = verify.metrics(f, y)
                if not annual:
                    history.append((x, s, y))
                counts["forecasts"] += f.size
                counts["valid"] += int(valid.sum()) * 40
                active = (np.abs(np.log(f/x["L_J"])) > EPS).sum(axis=1)
                # Reconstruct each control's QLIKE per ticker from its released contribution to M17.
                if annual:
                    ratios = np.where(valid, y / x["B"], 1.)
                    b = (ratios - 1 - np.log(ratios)).sum(0) / valid.sum(0)
                    personal = np.array([[b[j]+17*float(names_old[prefix+(c, n)]["dq"])
                                          for j, n in enumerate(names)] for c in controls])
                    lj = personal[controls.index("L_J")]
                    require(np.max(abs(personal.mean(1)-[float(old[prefix+(c,)]["loss"])
                                                         for c in controls])) < 1e-11, key)
                for i, number in enumerate(ROUNDS):
                    row_id = prefix + (str(number),)
                    r = ledger.pop(row_id)
                    q, rmse, mae = metrics[i]
                    measured = [float(r[m]) for m in ("loss", "rmse", "mae")]
                    np.testing.assert_allclose(measured, metrics[i], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(measured, metrics[i], rtol=1e-11, atol=0)
                    aq = all(q + EPS < float(old[prefix+(c,)]["loss"]) for c in controls)
                    ar = all(rmse <= float(old[prefix+(c,)]["rmse"]) for c in ("XP", "L_J"))
                    am = all(mae <= float(old[prefix+(c,)]["mae"]) for c in ("XP", "L_J"))
                    count = int((active[i] >= 22).sum())
                    ok = count >= 9 and aq and ar and am
                    require([count, int(aq), int(ar), int(am), int(ok)] ==
                            [int(r[k]) for k in ("active", "q_ok", "rmse_ok", "mae_ok", "win")], row_id)
                    counts["metrics"] += 3
                    if not annual:
                        wins[number, branch, h] += int(ok)
                        continue
                    d = diagnostics.pop(row_id)
                    ratio = np.where(valid, y/f[i], 1)
                    individual = (ratio - 1 - np.log(ratio)).sum(0)/valid.sum(0)
                    beat = np.all(individual[None, :] + EPS < personal, axis=0)
                    for j, n in enumerate(names):
                        t = tasks.pop(row_id+(n,))
                        require(int(t["better"]) == beat[j] and
                                abs(individual[j] - lj[j] - float(t["delta"])) < 1e-11, row_id+(n,))
                        counts["personal"] += 1
                    total = q - lj.mean()
                    require(abs(total-float(d["delta"])) < 1e-11 and
                            abs(total-float(d["level"])-float(d["profile"])) < 1e-11 and
                            abs(total-sum(float(d[k]) for k in ("low", "middle", "tail"))) < 1e-11, row_id)
                    quarters = wins[number, branch, h]
                    width = int(beat.sum())
                    passed = bool(ok and width >= 9 and quarters >= (3 if year == 2016 else 9))
                    result = decisions.pop((branch, h, str(number)))
                    require([quarters, len(warm), int(ok), width, int(passed)] ==
                            [int(result[k]) for k in ("quarters", "total", "outer", "breadth", "passed")], row_id)
                    group_pass[number] += int(passed)
                    counts["decisions"] += 1
                    counts["outer_block_wins"] += int(ok)
                    counts["passed"] += int(passed)
    require(not any((ledger, decisions, tasks, diagnostics)), "leftover")
    return dict(**counts, all6=[r for r in ROUNDS if group_pass[r] == 6], control_count=len(controls),
                independent_decisions=True, shared_input_loader=True, counter_increment=0)


if __name__ == "__main__":
    print(json.dumps(verify_all(), sort_keys=True, indent=2))
