"""Independent rational/log arithmetic. No historical input or author imports."""
from collections import defaultdict
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd, isfinite


def binary(x):
    x = float(x)
    if not isfinite(x):
        raise ValueError('nonfinite binary64')
    return Q.from_float(x)


@lru_cache(maxsize=60000)
def logarithm(x, precision):
    """Correctly rounded Decimal.ln bracketed by adjacent Decimal numbers."""
    x = Q(x)
    if x <= 0:
        raise ValueError('nonpositive logarithm')
    if x == 1:
        return Q(0), Q(0)
    with localcontext() as c:
        c.prec = precision
        c.Emax, c.Emin = 999999, -999999
        c.rounding = ROUND_FLOOR
        low = c.divide(Decimal(x.numerator), Decimal(x.denominator))
        c.rounding = ROUND_CEILING
        high = c.divide(Decimal(x.numerator), Decimal(x.denominator))
        a, b = c.ln(low), c.ln(high)
        return Q(c.next_minus(a)), Q(c.next_plus(b))


def log_zero(logs):
    """Rational powers: gcd refinement instead of factoring or huge products."""
    bases = defaultdict(Q)
    for x, w in logs.items():
        if x.numerator > 1:
            bases[x.numerator] += w
        if x.denominator > 1:
            bases[x.denominator] -= w
    while True:
        bases = {b: w for b, w in bases.items() if b != 1 and w}
        keys = list(bases)
        pair = None
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                g = gcd(a, b)
                if g > 1:
                    pair = a, b, g
                    break
            if pair:
                break
        if pair is None:
            return not bases
        a, b, g = pair
        ca, cb = bases.pop(a), bases.pop(b)
        bases = defaultdict(Q, bases)
        bases[g] += ca + cb
        bases[a // g] += ca
        bases[b // g] += cb


class Expression:
    def __init__(self, value=0, logs=None):
        self.value = Q(value)
        self.logs = {Q(k): Q(v) for k, v in (logs or {}).items() if v and k != 1}

    @classmethod
    def terms(cls, value, terms):
        collected = defaultdict(Q)
        for x, weight in terms:
            collected[Q(x)] += Q(weight)
        return cls(value, collected)

    def __add__(self, other):
        other = other if isinstance(other, Expression) else Expression(other)
        terms = defaultdict(Q, self.logs)
        for k, v in other.logs.items():
            terms[k] += v
        return Expression(self.value + other.value, terms)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -(other if isinstance(other, Expression) else Expression(other))

    def __mul__(self, weight):
        weight = Q(weight)
        return Expression(self.value * weight, {k: v * weight for k, v in self.logs.items()})

    __rmul__ = __mul__

    def bounds(self, precision=48):
        a = b = self.value
        for x, w in self.logs.items():
            lo, hi = logarithm(x, precision)
            a += w * (lo if w > 0 else hi)
            b += w * (hi if w > 0 else lo)
        return a, b

    def sign(self):
        if not self.logs:
            return (self.value > 0) - (self.value < 0)
        for p in (32, 64, 128, 256, 512, 1024, 2048):
            a, b = self.bounds(p)
            if a > 0:
                return 1
            if b < 0:
                return -1
            if p == 32 and self.value == 0 and log_zero(self.logs):
                return 0
        raise ArithmeticError('uncertified sign')

    def number(self):
        if self.sign() == 0:
            return 0.0
        for p in (48, 96, 192, 384):
            a, b = self.bounds(p)
            if float(a) == float(b):
                return float(a)
        raise ArithmeticError('uncertified export')


def loss(y, forecast):
    z = Q(y) / Q(forecast)
    if z <= 0:
        raise ValueError('positive loss target required')
    return Expression.terms(z - 1, [(Q(y), -1), (Q(forecast), 1)])


def difference(y, proposed, control):
    """Control loss minus proposed loss, including finite Y=0 continuation."""
    y, proposed, control = map(Q, (y, proposed, control))
    if y < 0 or min(proposed, control) <= 0:
        raise ValueError('invalid contrast')
    return Expression.terms(y * (1 / control - 1 / proposed), [(control, 1), (proposed, -1)])
