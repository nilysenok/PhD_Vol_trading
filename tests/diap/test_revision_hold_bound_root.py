"""Exhaust all campaign choices, checking the daily relaxation with direct intervals."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_hold_bound_author as author
import revision_hold_bound_check as reviewer


def dd(values):
    return min(sum(values[j+1:k+1], Fraction()) for j in range(len(values))
               for k in range(j, len(values)))


def test_all_half_choices():
    rng = random.Random(216)
    for _ in range(32):
        flows = [rng.randint(-7, 7)/1024 for _ in range(10)]
        cash = list(map(Fraction, flows))
        terms = {j: Fraction(rng.randrange(-7, 8), 1024) if j%3==1 else Fraction()
                 for j in range(1, 10)}
        exp = [True]*len(flows)
        a = author.limits(flows, exp, terms)
        b = reviewer.paper({i: (True, v) for i, v in enumerate(flows)}, terms)
        assert a == b
        top = [cash[0]]+[max(cash[i], (cash[i]+terms[i])/2) for i in range(1, 10)]
        assert a[4] == dd(cash)
        assert a[5] == dd(top)
        assert a[2] == sum(x > 0 for x in top)
        for bits in product([0, 1], repeat=3):
            path = cash.copy()
            for j, reduce in enumerate(bits):
                if reduce:
                    for k in range(3*j+1, 3*j+4):
                        path[k] = (cash[k]+terms[k])/2
            assert all(x <= y for x, y in zip(path, top))
            assert dd(path) <= a[5] <= a[6]
            assert sum(x > 0 for x in path) <= a[2] <= a[3]


def test_compare_strictness():
    import pytest
    from revision_hold_bound_compare import same
    sample = {'x': [0.0, 5]}
    assert same(sample, {'x':[2e-12,5]}) == 2e-12
    for bad in ([2.1e-12,5], [0.,5.], [0.,4], [float('nan'),5], [0.]):
        with pytest.raises(ValueError):
            same(sample, {'x':bad})
