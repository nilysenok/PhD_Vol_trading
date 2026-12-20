"""Audit signed DEV aggregates only, with decimal arithmetic and no forecasting imports."""
import csv
import hashlib
import io
import json
import subprocess
from collections import defaultdict
from decimal import Decimal as D
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[4]
REV = "aa376ce80f557ab5d4d23c49728bceaca6ea5ca5"
SCORE = "series_844_883/score.py"
DIGEST = "384662bee90c90638192153f9c85c3cf3d05567b3842db884fdc2ed00f5c2aef"
# These three intents hash the caller but omit score.py. Pin the commits publishing the receipts.
COMMITS = {984: "ac55b0bd9f2b9327b6d88b000290135495b81026",
           1034: "dcd13ffebe70cb3913100e6d33621860ab6d5dc0",
           1084: "bb630a0e04d015e0f94ab47cfe11d1172898ebad"}
OLD = range(844, 2134)
NEW = range(2134, 2144)
ALL = range(844, 2144)
CELLS = tuple(product(("2016", "2018"), (1, 5, 22)))
BRANCH = {"2016": "full", "2018": "T2019"}
TAIL = (("2016", 22), ("2018", 22))
EPS = D("1e-12")
ZERO = D(0)


def must(ok, *msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, rev=REV):
    return subprocess.check_output(["git", "cat-file", "blob", f"{rev}:docs/plany/gibrid/{path}"], cwd=ROOT)


def rows(blob):
    return csv.DictReader(io.StringIO(blob.decode("utf-8")))


def signed(folder, index, name):
    data = read(f"{folder}/{name}")
    must(sha(data) == index[name], folder, name)
    return data


def cell(r):
    k = (r["block"], int(r["h"]))
    must(k in CELLS and BRANCH[k[0]] == r["branch"], "calendar", k)
    return k


def load_base():
    base = "deep_842/data_polish2"
    receipt = read(base + "/QUALITY_RECEIPT.json")
    rc = json.loads(receipt)
    must(rc["counter_after"] == 229949 and rc["final_panels_read"] == 0, "base")
    ix = rc["outputs_sha256"]
    book = {}
    for r in rows(signed(base, ix, "ledger.csv")):
        if "Q" in r["block"]:
            continue
        key = cell(r), r["rule"]
        must(key not in book, key)
        book[key] = r
    names = {}
    for r in rows(signed(base, ix, "groups.csv")):
        if r["axis"] == "ticker" and r["rule"] == "L_J":
            k = cell(r), r["key"]
            must(k not in names, k)
            names[k] = int(r["n"])
    tickers = {i for k, i in names}
    must(len(book) == 6*26 and len(tickers) == 17 and set(names) == set(product(CELLS, tickers)), "base grid")
    for k in CELLS:
        base = book[k, "L_J"]
        size = int(base["days"]) - k[1]
        must(int(base["n"]) == size*17 and int(base["zeros"]) == 0
             and all(names[k, i] == size for i in tickers), "equal annual weights", k)
    return book, names, sha(receipt)


def releases():
    yield 844, 40, "series_844_883/results"
    for start, count in ((884, 5), (1134, 10), (1634, 10)):
        for wave in range(count):
            yield start+50*wave, 50, f"waves_{start}/results{wave+1}"
    yield 2134, 10, "fundamental_2133/result"


def chain(first, size, folder, before, previous):
    blob = read(folder + "/RECEIPT.json")
    rc = json.loads(blob)
    ix = rc["outputs"]
    inc = size*(396 if first == 2134 else 54) + (192 if first == 884 else 0)
    must(rc["completed"] is True and rc["final_admission"] is False
         and rc.get("panels", rc.get("final_panels_read")) == 0
         and rc["counter_before"] == before and rc["counter_after"] == before + inc, folder)
    intent = json.loads(signed(folder, ix, "RUN_INTENT.json" if first == 844 else "INTENT.json"))
    must(intent["prior"] == previous and intent.get("before", intent.get("counter_before")) == before, first)
    scorer = [v for k, v in intent["code"].items() if k.endswith("score.py")]
    if first in COMMITS:
        commit = COMMITS[first]
        must(not scorer and read(folder + "/RECEIPT.json", commit) == blob
             and sha(read(SCORE, commit)) == DIGEST
             and intent["code"]["experiment.py"] == sha(read("waves_884/experiment.py", commit)), first)
    else:
        must(scorer == [DIGEST], first, scorer)
    return ix, before + inc, sha(blob)


def annual(folder, ix, ids, name):
    result = {}
    for r in rows(signed(folder, ix, name + ".csv")):
        if "Q" in r["block"]:
            continue
        k = int(r["round"]), cell(r)
        must(k not in result, "duplicate", name, k)
        result[k] = r
    must(result.keys() == set(product(ids, CELLS)), name, folder)
    return result


def combine(folder, ix, ids, book, names, errors):
    ledger = annual(folder, ix, ids, "ledger")
    diagnostic = annual(folder, ix, ids, "diagnostics")
    personal = defaultdict(dict)
    for r in rows(signed(folder, ix, "tasks.csv")):
        key, i = (int(r["round"]), cell(r)), r["ticker"]
        must(key in ledger and i not in personal[key] and int(r["n"]) == names[key[1], i], key, i)
        personal[key][i] = D(r["delta"])
    out = {}
    for key, r in ledger.items():
        m, k = key
        base = book[k, "L_J"]
        d = diagnostic[key]
        must(len(personal[key]) == 17 and int(r["issued"]) == int(base["days"])*17
             and int(r["n"]) == int(base["n"]) == 17*int(d["days"]) and int(r["zeros"]) == 0, key)
        q = D(r["loss"])
        delta = q - D(base["loss"])
        level, profile, low, middle, tail = (D(d[f]) for f in ("level", "profile", "low", "middle", "tail"))
        for label, x in (("ledger", D(r["delta"])), ("diagnostics", D(d["delta"])),
                         ("personal", mean(personal[key].values())), ("components", level + profile),
                         ("bands", low + middle + tail)):
            errors[label] = max(errors[label], abs(delta-x))
            must(errors[label] < EPS, "delta", label, key, delta, x)
        out[key] = dict(q=q, level=level, profile=profile, tail=tail, other=low+middle)
    return out


def archive():
    book, names, previous = load_base()
    before = 229949
    must(sha(read(SCORE)) == DIGEST, SCORE)
    labels, data, hashes = {}, {}, {}
    errors = defaultdict(D)
    for first, size, folder in releases():
        ids = range(first, first+size)
        ix, before, previous = chain(first, size, folder, before, previous)
        lock = json.loads(signed(folder, ix, "FORECAST_LOCK.json" if first == 844 else "LOCK.json"))
        for k in CELLS:
            record = lock[f"{BRANCH[k[0]]}_{k[0]}_{k[1]}"]
            must(labels.setdefault(k, record["labels"]) == record["labels"]
                 and set(record["forecasts"]) == set(map(str, ids)), "lock", folder, k)
            for m in ids:
                hashes[m, k] = record["forecasts"][str(m)]
        data.update(combine(folder, ix, ids, book, names, errors))
    must(before == 303761 and data.keys() == hashes.keys() == set(product(ALL, CELLS)), "grid")
    print("27 releases", before, "absolute differences", dict(errors))
    for keys in (CELLS, TAIL):
        fingerprints = defaultdict(list)
        for m in OLD:
            fingerprints[tuple(hashes[m, k] for k in keys)].append(m)
        same = [group for group in fingerprints.values() if len(group) > 1]
        print("Forecast fingerprints", len(keys), len(fingerprints), "duplicates", same)
        for group in same:
            for k in keys:
                must(all(data[m, k] == data[group[0], k] for m in group), "unequal duplicate", group)
        must(same == ([] if keys == CELLS else [[1047, 1067], [1057, 1077]]), "duplicates")
    return book, data


def absolute(book, data):
    # Independent absolute decomposition with the normalized cross-sectional ratios.
    anchors = {}
    for r in rows(read("fundamental_2133/components.csv")):
        k = r["year"], int(r["h"])
        if k not in CELLS:
            continue
        label = r["name"]
        q = D(book[k, label]["loss"]) if label.startswith("DYN") else data[int(label), k]["q"]
        total = D(r["total"])
        pair = tuple(D(r[f]) for f in ("level", "profile"))
        must(abs(total-q) < EPS and abs(total-sum(pair)) < EPS and (label, k) not in anchors, label, k)
        anchors[label, k] = pair
    maximum = ZERO
    for k in CELLS:
        for j, field in enumerate(("level", "profile")):
            inferred = [anchors[str(m), k][j] - data[m, k][field] for m in (2134, 2136, 2142)]
            maximum = max(maximum, max(inferred)-min(inferred))
            for m in ALL:
                data[m, k][field] += inferred[0]
                must(data[m, k][field] >= 0, m, k, field)
        for m in ALL:
            x = data[m, k]
            must(abs(x["level"] + x["profile"] - x["q"]) < EPS, "absolute", m, k)
    must(maximum < EPS, "different L_J components", maximum)
    print("Maximum spread of inferred L_J components", maximum)
    return anchors


def margins(data, a, b):
    # Positive margins favor the old procedure a except where direction is explicitly reversed.
    def gain(field, k):
        return data[b, k][field] - data[a, k][field]

    return dict(q=min(gain("q", k) for k in CELLS),
                level=min(gain("level", k) for k in CELLS),
                profile=min(gain("profile", k) for k in CELLS),
                components=min(gain(f, k) for f, k in product(("level", "profile"), CELLS)),
                tail=min(-gain("tail", k) for k in TAIL),
                old_tail=min(gain("tail", k) for k in TAIL),
                other=min(gain("other", k) for k in TAIL),
                total22=min(gain("q", k) for k in TAIL))


def compare(data):
    groups = {}
    uncertain = defaultdict(int)
    for m in NEW:
        row = {p: margins(data, p, m) for p in OLD}
        for f in row[844]:
            strict = {p for p in OLD if row[p][f] > ZERO}
            guarded = {p for p in OLD if row[p][f] > EPS}
            uncertain[f] += len(strict ^ guarded)
            groups[m, f] = strict
        must(groups[m, "components"] <= groups[m, "q"], "components", m)
        print(m, {f: len(groups[m, f]) for f in row[844]})
    print("Strict vs EPS memberships changed", dict(uncertain))
    must(not any(uncertain.values()), "threshold sensitivity")
    both = set.intersection(*(groups[m, "components"] for m in NEW))
    print("All 10, QLIKE", len(set.intersection(*(groups[m, "q"] for m in NEW))))
    print("All 10, both components", sorted(both))
    print("QLIKE exceptions", sorted(set(OLD)-groups[2142, "q"]))
    print("Tail exceptions", sorted(set(OLD)-groups[2142, "tail"]))
    return groups, both


def compare_exports(groups, both):
    """Optional independent comparison only after computing all results from signed sources."""
    folder = Path(__file__).resolve().parent
    with (folder / "dominance.csv").open() as stream:
        index = list(csv.DictReader(stream))
    must(len(index) == len(OLD) and {int(r["old"]) for r in index} == set(OLD), "dominance grid")
    for r in index:
        m = int(r["old"])
        for f, target in (("loss", "q"), ("level", "level"), ("profile", "profile"),
                          ("both", "components"), ("tail", "tail")):
            must(r[f+"2142"] == str(m in groups[2142, target]), f, m)
        must(r["bothAll"] == str(m in both), "bothAll", m)
    with (folder / "comparisons.csv").open() as stream:
        rows_out = list(csv.DictReader(stream))
    must(len(rows_out) == 20 and {(D(r["epsilon"]), int(r["model"])) for r in rows_out}
         == set(product((ZERO, EPS), NEW)), "comparisons grid")
    for r in rows_out:
        m = int(r["model"])
        for f, target in (("loss", "q"), ("level", "level"), ("profile", "profile"),
                          ("both", "components"), ("new_wins_tail22", "tail")):
            must(int(r[f]) == len(groups[m, target]), f, m)
        must(int(r["all_ten"]) == len(both), m)
    print("PASS independent exports 1290 × 6 and 20 × 6")


def controls(book, data, anchors, both):
    def avg(m, cells):
        return mean(data[m, k]["q"] for k in cells)

    def closest(m, f):
        return min(margins(data, m, n)[f] for n in NEW)

    top = (min(OLD, key=lambda m: avg(m, CELLS)), min(OLD, key=lambda m: avg(m, TAIL)),
           min(both, key=lambda m: avg(m, CELLS)), max(OLD, key=lambda m: closest(m, "components")),
           max(OLD, key=lambda m: closest(m, "q")))
    must(top == (1391, 1431, 1472, 1385, 1339), top)
    print("Best means 6, h22, 6 in intersection, maximin components and Q", top)
    print("Maximin margins", closest(top[-2], "components"), closest(top[-1], "q"))
    print("ID mean6 mean22, old minus 2142 on h22 by tail, other, total (2016, 2018)")
    for m in (1136, 1281, 1339, 1385, 1391, 1431, 1445, 1472, 2134, 2142):
        changes = [data[m, k][f] - data[2142, k][f] for f, k in product(("tail", "other", "q"), TAIL)]
        print(m, *(f"{v:+.8f}" for v in [avg(m, CELLS), avg(m, TAIL), *changes]))
    for p in ("L_J", "XP", "DYN842_D", "DYN842_J"):
        counts = [sum(D(book[k, p]["loss"]) + EPS < data[m, k]["q"] for k in CELLS) for m in NEW]
        print(p, "Q wins over 2134–2143", counts)
        if p in ("L_J", "XP"):
            must(min(counts) == 6, p)
        else:
            print(p, "component wins over 2142",
                  sum(v + EPS < data[2142, k][f] for k in CELLS
                      for v, f in zip(anchors[p, k], ("level", "profile"))))
    for k in TAIL:
        print(k, "old Q, old tail, new tail leaders", min(OLD, key=lambda m: data[m, k]["q"]),
              min(OLD, key=lambda m: data[m, k]["tail"]), min(NEW, key=lambda m: data[m, k]["tail"]))
        for m in NEW:
            better = [p for p in OLD if data[p, k]["tail"] < data[m, k]["tail"]]
            must(better == ([] if k[0] == "2016" else [1136]), "tail", k, m)


def main(compare_first=False):
    book, data = archive()
    anchors = absolute(book, data)
    groups, both = compare(data)
    if compare_first:
        compare_exports(groups, both)
    for m in NEW:
        must(set(OLD) - groups[m, "tail"] == {1136}, "h22", m)
    must(len(groups[2142, "q"]) == 1276 and len(groups[2142, "components"]) == 359
         and len(both) == 53 and len(groups[2142, "tail"]) == 1289, "reported counts")
    missed = set(OLD) - groups[2142, "q"]
    must(missed == {973, 996, 1002, *range(1134, 1144), 1313}, "exceptions", missed)
    for k in CELLS:
        print("Old Q >= 2142", k, sorted(p for p in OLD if data[p, k]["q"] >= data[2142, k]["q"]))
    gap = min((abs(data[p, k][f]-data[m, k][f]), p, m, k, f)
              for p, m in product(OLD, NEW) for f in ("q", "level", "profile", "tail")
              for k in (TAIL if f == "tail" else CELLS))
    must(gap[0] > EPS, gap)
    print("Minimum pointwise absolute gap", gap)
    controls(book, data, anchors, both)
    print("PASS 1290 × 10 × 6, no new evaluations")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="compare independent exported tables")
    main(parser.parse_args().compare)
