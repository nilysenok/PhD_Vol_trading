"""Recount donor limits from published binary indicators, without subset pruning."""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parents[2]
    grid = defaultdict(set)
    names = set()
    for series, waves in [(884, 5), (1134, 10)]:
        for i in range(1, waves + 1):
            with (directory / f"waves_{series}/results{i}/tasks.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if int(row["h"]) == 5:
                        assert row["block"] in ("2016", "2018")
                        key = row["round"], row["block"]
                        names.add(row["ticker"])
                        grid[key].update([row["ticker"]] if int(row["better"]) else [])
    assert len(names) == 17 and len(grid) == 1500
    bit = {name: 2**k for k, name in enumerate(sorted(names))}
    options = set()
    for r in range(884, 1634):
        early, late = (grid[str(r), year] for year in ("2016", "2018"))
        options.add(tuple(sum(map(bit.get, group)) for group in (early, late, early & late)))
    count = [bin(j).count("1") for j in range(2**17)]
    for size, limits in enumerate(((4, 4), (7, 8), (9, 10)), 1):
        fixed = free = 0
        early_best = late_best = 0
        for group in combinations(options, size):
            x = y = common = 0
            for early, late, both in group:
                x |= early
                y |= late
                common |= both
            early_best = max(early_best, count[x])
            late_best = max(late_best, count[y])
            free = max(free, min(count[x], count[y]))
            # First take all both-year wins, then allocate one-sided names.
            m = count[x & ~y] + count[common]
            n = count[y & ~x] + count[common]
            remaining = count[(x & y) ^ common]
            if min(m, n) + remaining <= fixed:
                continue
            for k in range(remaining + 1):
                fixed = max(fixed, min(m + k, n + remaining - k))
        print(f"{size} donors, common set {fixed}/{free}, separate {early_best}/{late_best}")
        assert (fixed, free) == limits
        if size == 2:
            assert (early_best, late_best) == (10, 13)
    print("PASS donor bounds")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
