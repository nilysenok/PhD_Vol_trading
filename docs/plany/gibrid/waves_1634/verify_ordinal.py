"""Count simultaneous relabelings via bijections between three-block partitions."""

import csv
from collections import defaultdict
from itertools import chain, combinations, permutations, product
from math import isfinite
from operator import itemgetter
from pathlib import Path

if __package__:
    from .verify_order import _BITS, _STATUS
else:
    from verify_order import _BITS, _STATUS


def _refined():
    status = list(_STATUS)
    pending = {i for i in range(1, 256) if status[i] == 0}
    with Path(__file__).with_name("refined.csv").open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            keys = record["quarters"].split()
            group = sum(_BITS[key] for key in keys)
            value = int(record["status"])
            if len(set(keys)) != len(keys) or group not in pending or value not in (-1, 0, 1):
                raise ValueError(f"invalid refinement {keys}")
            pending.remove(group)
            status[group] = value
    if pending:
        raise ValueError("incomplete refinement")
    return status


def _targets():
    # Unordered feasible partitions of the true labels. Each bijection is
    # encoded in source group order, before undoing that ordering below.
    status = _refined()
    groups = {i: tuple(b for b in _BITS.values() if b & i)
              for i in range(1, 256) if status[i] >= 0}
    targets = defaultdict(list)
    for a, b, c in combinations(groups, 3):
        if a & b or b & c or a & c or (a | b | c) != 255:
            continue
        proven = min(status[a], status[b], status[c]) == 1
        for triple in permutations((groups[a], groups[b], groups[c])):
            sizes = tuple(map(len, triple))
            if sizes != tuple(sorted(sizes)):
                continue
            # Include every matching of blocks of equal size.
            for x, y, z in product(*(permutations(t) for t in triple)):
                targets[sizes].append((x + y + z, proven))
    return targets


def _partitions(scores):
    if scores.keys() != _BITS.keys() or not all(isfinite(x) for x in scores.values()):
        raise ValueError("expected finite values on all eight compulsory quarters")
    names = sorted(scores, key=scores.get)
    order = tuple(_BITS[k] for k in names)
    cuts = [i for i in range(1, 8) if scores[names[i - 1]] != scores[names[i]]]
    for i, j in combinations(cuts, 2):
        groups = [tuple(sorted(t)) for t in (order[:i], order[i:j], order[j:])]
        yield tuple(sorted(groups, key=lambda group: (len(group), group)))


def coverage(observed):
    """Count permutations permitting some optimistic or certified three-way cut."""
    if len(observed) != 220:
        raise ValueError("expected 220 scores")
    targets = _targets()
    source = {partition for scores in observed for partition in _partitions(scores)}
    possible, certified = set(), set()
    for groups in source:
        flat = tuple(chain.from_iterable(groups))
        undo = itemgetter(*(flat.index(bit) for bit in _BITS.values()))
        for labels, proven in targets[tuple(map(len, groups))]:
            # Same tuple for the same permutation, regardless of score or cuts.
            perm = undo(labels)
            possible.add(perm)
            if proven:
                certified.add(perm)
    return len(possible), len(certified)


def _test():
    def samples(values):
        return [dict(zip(_BITS, values))] * 220

    assert coverage(samples([0.] * 8)) == (0, 0)
    assert coverage(samples([0.] * 4 + [1.] * 4)) == (0, 0)
    # Exact three-way ties force a single partition. Counts are the number
    # of matching label partitions times permutations of and within blocks.
    assert coverage(samples([0, 1, 1, 1, 2, 2, 2, 2])) == (432, 288)
    assert coverage(samples([0, 0, 1, 1, 2, 2, 2, 2])) == (576, 384)
    assert coverage(samples([0, 0, 1, 1, 1, 2, 2, 2])) == (432, 144)
    increasing = samples(range(8))
    decreasing = samples(range(7, -1, -1))
    assert coverage(increasing) == coverage(increasing[:110] + decreasing[:110])
    print("PASS three-block bijections and ties", coverage(increasing))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use assertions")
    _test()
