"""Pure checks for S6-06 peer review. No I/O, no access to trading methods."""
import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from typing import Optional, Tuple


def require(test, *context):
    if not test:
        raise ValueError(context)


def natural(x):
    require(not isinstance(x, bool) and x is not None, 'integer', x)
    raw = Decimal(str(x))
    require(raw.is_finite() and raw >= 0 and raw == raw.to_integral_value(), 'integer', x)
    return int(raw)


def exact(x):
    require(not isinstance(x, bool) and x is not None, 'rational', x)
    return Fraction(x)


def sign(x):
    return int(x > 0) - int(x < 0)


class Compare:
    """Absolute tolerance on the supplied scale. Decisions never use this tolerance."""
    def __init__(self):
        self.count = 0
        self.largest = 0.0
        self.where = None

    def close(self, a, b, where):
        a, b = float(a), float(b)
        require(math.isfinite(a) and math.isfinite(b), where, a, b)
        diff = abs(a - b)
        require(diff <= 2e-12, where, a, b, diff)
        if diff > self.largest:
            self.where, self.largest = str(where), diff
        self.count += 1

    def optional(self, a, b, where):
        if a is None or b is None:
            require(a is b, where, a, b)
        else:
            self.close(a, b, where)


@dataclass(frozen=True)
class Difference:
    mass: int
    # In order: original per-trade cumulative difference, fresh sum, exact sum.
    values: Tuple[Optional[Fraction], Optional[Fraction], Optional[Fraction]]
    stable: Optional[bool]

    def __post_init__(self):
        require(type(self.mass) is int and self.mass >= 0, 'mass', self.mass)
        require(len(self.values) == 3, 'three sums', self.values)
        if self.mass == 0:
            require(self.values == (None, None, None) and self.stable is None,
                    'missing estimates', self)
        else:
            require(all(isinstance(x, Fraction) for x in self.values), 'ratios', self)
            require(self.stable is (len({sign(x) for x in self.values}) == 1),
                    'agreement', self)

    @property
    def totals(self):
        # A sum over an empty set is zero. Its mean and sign remain undefined.
        if self.mass == 0:
            return (Fraction(0),) * 3
        return tuple(self.mass * x for x in self.values)

    @property
    def signs(self):
        return tuple(sign(x) if x is not None else None for x in self.values)

    def verify(self, reported, signs, stable, check, where):
        require(len(reported) == 3 and tuple(signs) == self.signs,
                where, 'sign', signs, self.signs)
        require(stable is self.stable, where, 'stable', stable)
        for i, (x, y) in enumerate(zip(reported, self.values)):
            check.optional(x, y, (where, i))


def check_folds(base, tickers, years, expected_tickers, expected_years):
    """Removing a ticker removes complete strata. A year need not remove complete strata."""
    expected_tickers, expected_years = set(expected_tickers), set(expected_years)
    require(set(tickers) == expected_tickers and len(tickers) == 17, 'ticker keys', set(tickers))
    require(set(years) == expected_years and len(years) in (3, 4), 'year keys', set(years))
    require(all(x.mass <= base.mass for x in (*tickers.values(), *years.values())),
            'mass increase')
    require(sum(x.mass for x in tickers.values()) == 16 * base.mass, 'ticker mass')
    require(sum(x.mass for x in years.values()) <= (len(years) - 1) * base.mass,
            'year mass upper bound')
    contributions = {}
    for key, x in tickers.items():
        w = base.mass - x.mass
        raw = tuple(a - b for a, b in zip(base.totals, x.totals))
        require(w or not any(raw), 'zero ticker weight with nonzero numerator', key)
        contributions[key] = (w, raw)
    for i, value in enumerate(base.totals):
        require(sum(x[1][i] for x in contributions.values()) == value,
                'ticker numerator', i)
    return contributions


def key_index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[name] for name in fields)
        require(all(v is not None and v != '' for v in key) and key not in result, 'key', key)
        result[key] = row
    return result


def same_keys(rows, expected, where):
    keys = list(expected)
    require(len(keys) == len(set(keys)), 'duplicate expected', where)
    have, need = set(rows), set(keys)
    require(have == need, where, 'missing, extra', list(need-have)[:4], list(have-need)[:4])


def overlap_index(rows, names):
    names = set(names)
    require(len(names) == 25, 'book count', len(names))
    pairs = {}
    for a, b, item in rows:
        key = tuple(sorted((a, b)))
        require(a != b and key not in pairs, 'overlap key', key)
        pairs[key] = item
    same_keys(pairs, combinations(sorted(names), 2), '300 unordered pairs')
    return pairs


def check_strata(rows, mass, overall, check, where):
    """Rows are (weight within group, contribution to mean in bp); groups must partition."""
    total = sum(natural(w) for w, _ in rows)
    require(total == mass, where, 'partition mass', total, mass)
    if mass:
        require(all(x is not None or not w for w, x in rows), where, 'missing weighted term')
        require(all(w or x is None or x == 0 for w, x in rows), where, 'zero mass weight')
        check.close(math.fsum(x for _, x in rows if x is not None), overall, where)
    else:
        require(overall is None and all(x is None for _, x in rows), where, 'empty partition')


@dataclass(frozen=True)
class Money:
    """Contributions in shares of portfolio, after division by 17. Fees and load signed as cost."""
    gross: float
    fees: float
    net: float
    load: float
    excess: float

    def reconcile(self, check, where):
        require(self.fees >= 0, where, 'negative fees')
        check.close(self.gross - self.fees, self.net, (where, 'net'))
        check.close(self.net - self.load, self.excess, (where, 'excess'))

    def units(self, buys, sells, check, where):
        """Use only on a full round-trip cohort including its actual terminal statuses."""
        n, m = natural(buys), natural(sells)
        require(m <= n, where, 'sells', n, m)
        self.reconcile(check, where)
        check.close(self.fees, (n + m) / 34000, (where, 'sides'))
        if not n:
            check.close(self.gross, 0, (where, 'gross, no fills'))
            check.close(self.load, 0, (where, 'load, no fills'))
            return (None,) * 4
        fee = 5 * (n + m) / n
        paid = 170000 * self.load / n
        gross = 170000 * self.gross / n
        check.close(self.net, n * (gross - fee) / 170000, (where, 'unit net'))
        check.close(self.excess, n * (gross - fee - paid) / 170000, (where, 'unit excess'))
        return gross, fee, paid, fee + paid


def to_tie(delta, daytime_purchases):
    """Signed change in bp per daytime buy needed to offset the full-book difference."""
    n = natural(daytime_purchases)
    return -170000 * delta / n if n else None


def evening(whole, ref, day, retained_change, added, direct, earlier, check, where):
    """Lost terms carry the net of the original REF fills, which can itself be negative."""
    gap = math.fsum((retained_change, added, -direct, -earlier))
    check.close(whole - ref, day + gap, (where, 'day + change of night'))
    return gap


def renewal(orders, bought, cancelled, pending, displaced, displaced_after_cancel,
            ref_buys, where):
    n, b, c, p, lost, lost_c, old = map(natural, (orders, bought, cancelled, pending,
                                                     displaced, displaced_after_cancel, ref_buys))
    require(n == b + c + p, where, 'order states')
    require(lost_c <= min(lost, c) and lost <= min(n, old), where, 'displacement')
    require(lost - lost_c <= b + p, where, 'displacement of filled or pending orders')


def chronology(g, u, k, r, r_below_p):
    for x in (g, u, k, r):
        require(x is None or type(x) is int and 0 <= x <= 8, 'bar', x)
    if u is not None:
        require(g is not None and g <= u <= 6, 'g,u')
    if k is not None:
        require(u is not None and u < k <= 7, 'u,k')
    if r is not None:
        require(k is not None and k < r <= 8, 'k,r')
    if r_below_p:
        require(r is not None and r < 8, 'C requires final above P')
    return tuple(b - a if a is not None and b is not None and b > a else None
                 for a, b in ((g, u), (u, k), (k, r), (r, 8)))
