"""Fictional rows only. Neither S6's code nor any study data are loaded."""
from fractions import Fraction as F
from itertools import combinations
from math import nan, inf
import pytest

from peer606.invariants import (
    Compare, Difference, Money, check_folds, check_strata, chronology, evening, exact,
    key_index, natural, overlap_index, renewal, same_keys, sign, to_tie,
)


def item(w, values):
    q = tuple(map(F, values))
    return Difference(w, q, len(set(map(sign, q))) == 1)


EMPTY = Difference(0, (None, None, None), None)


@pytest.mark.parametrize('bad', [True, -1, 1.1, '12.3', 'NaN', 'Infinity', None])
def test_bad_count(bad):
    with pytest.raises(ValueError):
        natural(bad)


def test_values():
    assert natural('120.0') == 120 and natural(0) == 0
    assert exact('1/3') == F(1, 3) and exact('0.1') != exact(0.1)
    for x in (True, None, 'infinity'):
        with pytest.raises(ValueError):
            exact(x)


@pytest.mark.parametrize('bad', [inf, -inf, nan, 2.001e-12])
def test_not_close(bad):
    with pytest.raises(ValueError):
        Compare().close(0, bad, 'finite')


def test_absent_and_zero():
    check = Compare()
    EMPTY.verify([None] * 3, [None] * 3, None, check, 'no mass')
    item(1, [0, 0, 0]).verify([0.] * 3, [0] * 3, True, check, 'zero')
    assert check.count == 3 and check.largest == 0
    with pytest.raises(ValueError):
        check.optional(0., None, 'not zero')
    with pytest.raises(ValueError):
        Difference(0, (F(0),) * 3, True)
    with pytest.raises(ValueError):
        Difference(1, (None,) * 3, None)


def test_sign_before_formatting():
    tiny = F(1, 2**1200)
    d = item(11, [tiny, -tiny, 0])
    d.verify([0.] * 3, [1, -1, 0], False, Compare(), 'same display')
    with pytest.raises(ValueError):
        d.verify([0.] * 3, [0] * 3, True, Compare(), 'incorrect zeros')
    with pytest.raises(ValueError):
        Difference(11, d.values, True)


def sample():
    # 3 matched units of symbol 0, 2 of symbol 1, all other observations unmatched.
    a = item(3, [F(3, 7), 0, F(1, 4)])
    b = item(2, [-1, F(1, 5), F(-3, 8)])
    total = item(5, [(x + y)/5 for x, y in zip(a.totals, b.totals)])
    t = dict.fromkeys(range(17), total)
    t[0], t[1] = b, a
    y = {0: EMPTY, 1: a, 2: b}
    return total, t, y


def test_exact_numerators_and_year_bound():
    base, t, y = sample()
    raw = check_folds(base, t, y, range(17), range(3))
    assert raw[0] == (3, t[1].totals) and raw[1] == (2, t[0].totals)
    assert raw[16] == (0, (F(0),) * 3)
    assert sum(x.mass for x in y.values()) < 2 * base.mass
    y[0] = base
    check_folds(base, t, y, range(17), range(3))


@pytest.mark.parametrize('bad', ['name', 'year', 'numerator', 'no_weight',
                                 'ticker_mass', 'year_bound', 'increase'])
def test_folds_reject(bad):
    base, t, y = sample()
    if bad == 'name':
        t[17] = t.pop(0)
    elif bad == 'year':
        y[3] = y.pop(0)
    elif bad == 'numerator':
        t[0] = item(2, [*t[0].values[:2], t[0].values[2] + F(1, 2**100)])
    elif bad == 'no_weight':
        t[3] = item(5, [-v for v in base.values])
    elif bad == 'ticker_mass':
        t[1] = EMPTY
    elif bad == 'year_bound':
        y = dict.fromkeys(range(3), base)
    elif bad == 'increase':
        y[0] = item(6, [0, 0, 0])
    with pytest.raises(ValueError):
        check_folds(base, t, y, range(17), range(3))


def test_empty_folds():
    expected = check_folds(EMPTY, dict.fromkeys(range(17), EMPTY),
                           dict.fromkeys(range(4), EMPTY), range(17), range(4))
    assert len(expected) == 17


def test_partition():
    check = Compare()
    check_strata([(1, 2.), (3, -1.5)], 4, .5, check, 'contributors')
    check_strata([], 0, None, check, 'empty')
    with pytest.raises(ValueError):
        check_strata([(1, 8.), (3, -2.)], 4, .5, check, 'subgroup means')
    with pytest.raises(ValueError):
        check_strata([(1, 2.), (3, -1.5)], 3, .5, check, 'overlapping groups')


def test_unique():
    index = key_index([{'a': 'C', 'b': 'CF'}, {'a': 'C', 'b': 'CU'}], ['a', 'b'])
    same_keys(index, [('C','CU'), ('C','CF')], 'names')
    with pytest.raises(ValueError):
        key_index([{'a': 'C'}, {'a': 'C'}], ['a'])
    with pytest.raises(ValueError):
        same_keys(index, [('C', 'CF'), ('C', 'CP')], 'substitution')


def test_overlap():
    rows = [(x, y, 0) for x, y in combinations(range(25), 2)]
    assert len(overlap_index(rows, range(25))) == 300
    for extra in ([], [(1, 0, 1)], [(1, 1, 0)]):
        with pytest.raises(ValueError):
            overlap_index(rows[:-1] + extra, range(25))


def test_actual_sales_and_expenses():
    check = Compare()
    s = Money(50/170000, 15/170000, 35/170000, 9/170000, 26/170000)
    assert s.units(2, 1, check, 'censored') == pytest.approx((25., 7.5, 4.5, 12.))
    assert Money(0, 0, 0, 0, 0).units(0, 0, check, 'empty') == (None,) * 4
    with pytest.raises(ValueError):
        s.units(2, 2, check, 'invented sale')
    with pytest.raises(ValueError):
        s.units(1, 2, check, 'wrong cohort')
    with pytest.raises(ValueError):
        Money(1, .1, .9, .2, .5).reconcile(check, 'double charge')
    assert to_tie(-.001, 10) == 17 and to_tie(.001, 10) == -17
    assert to_tie(-.001, 0) is None


def test_cancellations():
    renewal(4, 2, 1, 1, 2, 1, 3, 'two displaced nights')
    for args in [(4, 2, 1, 0, 2, 1, 3), (4, 2, 1, 1, 2, 2, 3),
                 (4, 2, 1, 1, 2, 1, 1), (4, 2, 1, 1, 4, 0, 5)]:
        with pytest.raises(ValueError):
            renewal(*args, 'wrong count')
    gap = evening(.12, .10, -.01, .01, .03, -.01, .02, Compare(), 'negative lost')
    assert gap == pytest.approx(.03)
    with pytest.raises(ValueError):
        evening(.12, .10, -.01, .01, .03, .01, .02, Compare(), 'wrong lost sign')


def test_coincident_endpoints():
    assert chronology(3, 3, 4, 8, False) == (None, 1, 4, None)
    assert chronology(3, 4, 5, 6, True) == (1, 1, 1, 2)
    assert chronology(8, None, None, None, False) == (None,) * 4


@pytest.mark.parametrize('row', [(1, 0, 1, 2, False), (0, 3, 3, 4, False),
                                 (1, 1, 2, 2, False), (2, 2, 3, 8, True),
                                 (5, 7, None, None, False), (1, None, 2, 3, False)])
def test_bad_order(row):
    with pytest.raises(ValueError):
        chronology(*row)


def invented_d(rows):
    # Derive a mass and three averages from a fully invented uneven sample.
    cells = {}
    for symbol, year, level, side, outcomes in rows:
        cells.setdefault((symbol, level), ([], []))[side].append(outcomes)
    totals, mass = [F(0)] * 3, 0
    for sides in cells.values():
        w = min(map(len, sides))
        if w:
            mass += w
            for side, values in enumerate(sides):
                for i in range(3):
                    totals[i] += (2 * side - 1) * w * sum(x[i] for x in values) / len(values)
    return item(mass, [value / mass for value in totals]) if mass else EMPTY


@pytest.mark.parametrize('period', [3, 4])
def test_unbalanced_years(period):
    rows = []
    for s in range(17):
        for y in range(period):
            for level in range(2):
                for side in range(2):
                    for case in range((s + level + 2 * y + side) % 4):
                        x = F(7 * s - 5 * y + case - side, 32)
                        rows.append((s, y, level, side, (x, x + F(case, 2**70), x + F(y, 3**40))))
    base = invented_d(rows)
    by_name = {s: invented_d([row for row in rows if row[0] != s]) for s in range(17)}
    by_year = {y: invented_d([row for row in rows if row[1] != y]) for y in range(period)}
    bound = (period - 1) * base.mass
    observed = sum(x.mass for x in by_year.values())
    # Four years contain two full repetitions, with the same lighter side after omission.
    if period == 4:
        assert observed == bound == 408
    else:
        assert observed < bound
    result = check_folds(base, by_name, by_year, range(17), range(period))
    for s, (weight, contributions) in result.items():
        own = invented_d([row for row in rows if row[0] == s])
        assert (weight, contributions) == (own.mass, own.totals)
