"""Upper bounds from annual DEV h5 loss gaps. No forecasts or model parameters."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRANCH = {"full": "2016", "T2019": "2018"}
EPS = 1e-12


def read(directory, receipt, kind):
    filename = kind + ".csv"
    path = directory / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["outputs"][filename]
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["h"] == "5":
                year = BRANCH[row["branch"]]
                if kind == "tasks":
                    assert row["block"] == year
                yield (int(row["round"]), year), row


def load():
    data, decisions, offsets = {}, {}, {}
    for series, count in [(884, 5), (1134, 10)]:
        for wave in range(1, count + 1):
            directory = ROOT / f"waves_{series}/results{wave}"
            receipt = json.loads((directory / "RECEIPT.json").read_text())
            assert receipt["completed"] and receipt["panels"] == 0 and not receipt["final_admission"]
            first = series + 50 * (wave - 1)
            for key, row in read(directory, receipt, "decision"):
                assert key not in decisions and first <= key[0] < first + 50
                decisions[key] = int(row["breadth"])
            for key, row in read(directory, receipt, "tasks"):
                name = row["ticker"]
                assert first <= key[0] < first + 50 and name not in data.setdefault(key, {})
                g, delta = float(row["gap"]), float(row["delta"])
                assert math.isfinite(g) and math.isfinite(delta) and int(row["n"]) > 0
                assert int(row["better"]) == (g < -EPS)
                offset = offsets.setdefault((name, key[1]), g - delta)
                assert offset >= -EPS and abs(g - delta - offset) < 1e-11
                data[key][name] = g
    names = sorted(data[884, "2016"])
    assert len(names) == 17 and set(data) == set(decisions) and len(data) == 1500
    for key, row in data.items():
        assert sorted(row) == names and decisions[key] == sum(x < -EPS for x in row.values())
    return data, names, offsets


def bound(pairs):
    both = early = late = either = 0
    states = {(0, 0)}
    for options in pairs:
        states = {(i + x, j + y) for i, j in states for x, y in options}
        if (1, 1) in options:
            both += 1
        elif (1, 0) in options and (0, 1) in options:
            either += 1
        elif (1, 0) in options:
            early += 1
        elif (0, 1) in options:
            late += 1
    ceiling = both + min(early + either, late + either, (early + late + either) // 2)
    assert ceiling == max(map(min, states))
    return both, early, late, either, ceiling


def grouped_limits(data, names, size):
    """At most size donor procedures. Preserve separate masks for simultaneous wins."""
    pool = set()
    for r in range(884, 1634):
        x, y = (sum(1 << j for j, i in enumerate(names) if data[r, t][i] < -EPS)
                for t in BRANCH.values())
        pool.add((x, y, x & y))
    keep = [(x, y, z) for x, y, z in pool
            if not any((x | u, y | v, z | w) == (u, v, w)
                       for u, v, w in pool - {(x, y, z)})]
    pop = lambda bits: bin(bits).count("1")
    fixed = free = 0
    for group in itertools.combinations_with_replacement(keep, size):
        x = y = z = 0
        for u, v, w in group:
            x, y, z = x | u, y | v, z | w
        annual = min(pop(x), pop(y))
        cap = min(annual, (pop(x | y) + pop(z)) // 2)
        options = [{((u >> j) & 1, (v >> j) & 1) for u, v, _ in group} for j in range(len(names))]
        assert cap == bound(options)[-1]
        fixed, free = max(fixed, cap), max(free, annual)
    return fixed, free


def main():
    for pattern in itertools.product(range(1, 16), repeat=3):
        bound([{divmod(j, 2) for j in range(4) if mask & (1 << j)} for mask in pattern])
    data, names, offsets = load()
    years = tuple(BRANCH.values())
    for size in (1, 2, 3):
        fixed, free = grouped_limits(data, names, size)
        print(f"donors={size} fixed={fixed} free={free}")
    banks = [(884, 1633), (1434, 1458), (1459, 1483), (1534, 1583), (1584, 1633),
             (1434, 1483), (1534, 1633), (1434, 1633), (884, 1133), (1134, 1633)]
    for lo, hi in banks:
        grid = range(lo, hi + 1)
        options = [{tuple(int(data[r, y][i] < -EPS) for y in years) for r in grid} for i in names]
        shared = max(min(sum(g < -EPS for g in data[r, y].values()) for y in years) for r in grid)
        c, m, n, k, fixed = bound(options)
        print(f"{lo}-{hi} common={shared} both={c} early={m} late={n} either={k} fixed={fixed}")
        for year, year_max in zip(years, (c + m + k, c + n + k)):
            rows = [data[r, year] for r in grid]
            count = [sum(x < -EPS for x in row.values()) for row in rows]
            best = [min(row[i] for row in rows) for i in names]
            assert shared <= fixed <= year_max == sum(g < -EPS for g in best)
            ninth = min(sorted(row.values())[8] for row in rows)
            print(f"{year} max={max(count)} pass={sum(x >= 9 for x in count)}"
                  f" free={year_max} ninth={ninth:.9f} free9={sorted(best)[8]:.9f}")
    print("ticker   wins16 wins18 same_id    min16     min18   LJ_gap16 LJ_gap18")
    for i in names:
        seq = [[data[r, y][i] for r in range(884, 1634)] for y in years]
        wins = [{k for k, g in enumerate(v) if g < -EPS} for v in seq]
        print(f"{i:6} {len(wins[0]):7} {len(wins[1]):6} {len(set.intersection(*wins)):7}"
              f" {min(seq[0]):9.6f} {min(seq[1]):9.6f}"
              f" {offsets[i, years[0]]:9.6f} {offsets[i, years[1]]:9.6f}")
    print(f"PASS {sum(map(len, data.values()))} DEV cells, {len(data)} decisions")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
