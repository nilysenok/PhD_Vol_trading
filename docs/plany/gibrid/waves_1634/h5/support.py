"""Fixed assignment of one unchanged annual DEV procedure per name in both years."""
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [(base + 50 * i, ROOT / f"waves_{base}/results{i+1}/tasks.csv")
         for base, n in [(884, 5), (1134, 10), (1634, 1)] for i in range(n)]
EPS = Decimal("1e-12")


def personal():
    gaps, offsets, counts = {}, {}, {}
    for start, path in FILES:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["h"] != "5":
                    continue
                number = int(row["round"])
                year = int(row["block"])
                name = row["ticker"]
                assert start <= number < start + 50
                assert (row["branch"], year) in (("full", 2016), ("T2019", 2018))
                key = name, number, year
                assert key not in gaps
                gap = Decimal(row["gap"])
                offset = gap - Decimal(row["delta"])
                n = int(row["n"])
                slot = name, year
                assert n == counts.setdefault(slot, n) and n > 0
                assert abs(offsets.setdefault(slot, offset) - offset) < Decimal("1e-11")
                assert gap.is_finite() and (gap < -EPS) == int(row["better"])
                gaps[key] = gap
    assert len(gaps) == 27200 and len(offsets) == 34
    return gaps


def independent():
    """Re-read binary indicators. No gaps, set formula or externally assigned names."""
    choices = defaultdict(dict)
    for _, path in FILES:
        with path.open() as stream:
            columns = csv.reader(stream)
            assert next(columns) == "round branch block h ticker n delta gap better".split()
            for no, branch, _, horizon, stock, *rest in columns:
                if int(horizon) == 5:
                    choices[stock].setdefault(int(no), {})[branch] = int(rest[-1])
    assert len(choices) == 17
    return choices


def reachable(choices, bank):
    states = {(0, 0, 0)}
    for rows in choices.values():
        actions = {(rows[r]["full"], rows[r]["T2019"]) for r in bank}
        states = {(a + x, b + y, c + x * y) for a, b, c in states for x, y in actions}
    return states


def changes(choices, bank, expected, either):
    # For each possible number of joint successes track the fewest substitutions.
    dp = {0: 0}
    for rows in choices.values():
        actions = {(0, 0)}
        if any(rows[r]["full"] and rows[r]["T2019"] for r in bank):
            actions.add((1, 0))
        elif all(any(rows[r][b] for r in bank) for b in ("full", "T2019")):
            actions.add((1, 1))
        nxt = {}
        for achieved, spent in dp.items():
            for win, cost in actions:
                k = achieved + win
                nxt[k] = min(nxt.get(k, 18), spent + cost)
        dp = nxt
    limits = [max(h for h, n in dp.items() if n <= k) for k in range(18)]
    assert limits == [min(expected+k, either) for k in range(18)]
    print("common with k changes", limits)


def report(gaps, choices, lo, hi):
    bank = range(lo, hi + 1)
    x, y, z, worst = set(), set(), set(), []
    print(f"{lo}-{hi}")
    for name in sorted(choices):
        early = {r for r in bank if gaps[name, r, 2016] < -EPS}
        late = {r for r in bank if gaps[name, r, 2018] < -EPS}
        shared = early & late
        for pool, hits in ((x, early), (y, late), (z, shared)):
            if hits:
                pool.add(name)
        best = min(max(gaps[name, r, 2016], gaps[name, r, 2018]) for r in bank)
        assert bool(shared) == (best < -EPS)
        worst.append(best)
        if lo == 884 and hi == 1683:
            minima = [min(gaps[name, r, t] for r in bank) for t in (2016, 2018)]
            print(f"{name:<5} {len(early):3} {len(late):3} {len(shared):3}"
                  f" {minima[0]:10.7f} {minima[1]:10.7f} {best:10.7f}")
    common = len(z)
    separate = min(len(x), len(y), (len(x | y) + common) // 2)
    states = reachable(choices, bank)
    assert common == max(c for _, _, c in states)
    assert separate == max(min(a, b) for a, b, _ in states)
    assert any(min(a, b) == separate and c == common for a, b, c in states)
    assert (sorted(worst)[8] < -EPS) == (common >= 9)
    print("available", len(x), len(y), "union", len(x | y), "same", common, sorted(z),
          "fixed", separate, "minimax9", sorted(worst)[8])
    changes(choices, bank, common, len(x & y))
    print("min overlap at 9", min((c for a, b, c in states if min(a, b) >= 9), default=None))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    raw, binary = personal(), independent()
    for lower, upper in [(884, 1633), (1634, 1683), (884, 1683)]:
        report(raw, binary, lower, upper)
    print("PASS", len(raw), "h5 DEV cells, two paths")
