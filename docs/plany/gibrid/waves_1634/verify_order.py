"""Enumerate ordered h22 partitions using only the three published DEV certificates."""

import csv
from itertools import combinations
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLD = "T2019_2015Q1_22"


def _rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _certificates():
    calendar = {f"T2019_{year}Q{q}_22" for year in range(2015, 2018) for q in range(1, 5)}
    single = {}
    for row in _rows("scale.csv"):
        key = row["block"]
        if key.startswith("T2019_"):
            if key in single:
                raise ValueError(f"duplicate {key}")
            single[key] = int(row["status"])
    if set(single) != calendar or set(single.values()) != {-1, 1} or single[COLD] != 1:
        raise ValueError("unexpected singleton certificates")
    names = tuple(sorted(k for k in calendar if single[k] == 1 and k != COLD))
    if len(names) != 8:
        raise ValueError("expected eight compulsory quarters")
    bit = {name: 1 << j for j, name in enumerate(names)}
    given = {bit[k]: single[k] for k in names}

    def add(keys, status):
        if len(set(keys)) != len(keys) or status not in (-1, 0, 1):
            raise ValueError(keys)
        mask = sum(bit[k] for k in keys)
        if mask in given:
            raise ValueError(f"duplicate subset {keys}")
        given[mask] = status

    for row in _rows("common.csv"):
        pair = row["left"], row["right"]
        if pair == ("ALL9", "ALL9") or COLD in pair:
            continue
        add(pair, int(row["status"]))
    if len(given) != 8 + 28:
        raise ValueError("incomplete pair certificates")
    for row in _rows("regime_groups.csv"):
        keys = row["quarters"].split()
        if len(keys) < 3:
            raise ValueError(keys)
        add(keys, int(row["status"]))

    excluded = [m for m, status in given.items() if status == -1]
    result = [0] * 256
    for m in range(1, 256):
        if any(m & bad == bad for bad in excluded):
            if m in given and given[m] != -1:
                raise ValueError(f"inconsistent certificates for {m}")
            result[m] = -1
        else:
            result[m] = given.get(m, 0)
    return bit, tuple(result)


_BITS, _STATUS = _certificates()
_CUTS = tuple((sum(1 << (j - 1) for j in split), (0,) + split + (8,))
              for n in range(8) for split in combinations(range(1, 8), n))


def _enumerate(order, scores, statuses):
    prefix = [0]
    ties = 0
    for j, key in enumerate(order):
        if j and scores[key] == scores[order[j - 1]]:
            ties |= 1 << (j - 1)
        prefix.append(prefix[-1] | _BITS[key])
    possible = proven = 9
    for cuts, endpoints in _CUTS:
        if cuts & ties:
            continue
        status = min(statuses[prefix[a] ^ prefix[b]]
                     for a, b in zip(endpoints, endpoints[1:]))
        if status >= 0:
            possible = min(possible, len(endpoints) - 1)
        if status == 1:
            proven = min(proven, len(endpoints) - 1)
    return possible, proven


def limits(scores: dict[str, float]) -> tuple[int, int]:
    """Return optimistic and certified minimum segment counts, or 9 if impossible."""
    if scores.keys() != _BITS.keys() or not all(isfinite(x) for x in scores.values()):
        raise ValueError("expected a finite scalar per compulsory quarter")
    return _enumerate(sorted(scores, key=scores.get), scores, _STATUS)


def _test():
    assert len({cuts for cuts, _ in _CUTS}) == 128
    ordered = tuple(_BITS)
    unique = dict(zip(ordered, range(8)))
    constant = dict.fromkeys(ordered, 0.)
    assert limits(constant) == (9, 9)
    assert limits(unique) == limits({k: -x for k, x in unique.items()})
    assert _enumerate(ordered, constant, [1] * 256) == (1, 1)
    assert _enumerate(ordered, constant, [0] * 256) == (1, 9)
    alone = [1 if m in _BITS.values() else -1 for m in range(256)]
    assert _enumerate(ordered, unique, alone) == (8, 8)
    almost = dict(unique)
    almost[ordered[1]] = 0.
    assert _enumerate(ordered, almost, alone) == (9, 9)
    almost[ordered[1]] = 1.e-14
    assert _enumerate(ordered, almost, alone) == (8, 8)
    for m in range(1, 256):
        tied = {key: 0 if flag & m else j + 1 for j, (key, flag) in enumerate(_BITS.items())}
        lower, upper = limits(tied)
        assert 1 <= lower <= upper <= 9
        if _STATUS[m] < 0:
            assert lower == 9
        if _STATUS[m] == 1:
            assert upper <= 9 - bin(m).count("1")
    print("PASS 128 partitions, 255 tied subsets, chronological", limits(unique))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use assertions")
    _test()
