"""Directed Decimal intervals; no project data or author implementation."""
from dataclasses import dataclass
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction
from functools import lru_cache

PREC = 80


def fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        return Fraction.from_float(value)
    return Fraction(value)


def directed(fn, rounding):
    with localcontext() as c:
        c.prec = PREC
        c.rounding = rounding
        return +fn()


@dataclass(frozen=True)
class I:
    lo: Decimal
    hi: Decimal

    @classmethod
    def of(cls, x):
        if isinstance(x, cls):
            return x
        x = fraction(x)
        n, d = Decimal(x.numerator), Decimal(x.denominator)
        return cls(directed(lambda: n / d, ROUND_FLOOR),
                   directed(lambda: n / d, ROUND_CEILING))

    def __add__(self, other):
        o = I.of(other)
        return I(directed(lambda: self.lo + o.lo, ROUND_FLOOR),
                 directed(lambda: self.hi + o.hi, ROUND_CEILING))

    __radd__ = __add__

    def __neg__(self):
        return I(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other):
        return self + -I.of(other)

    def __rsub__(self, other):
        return I.of(other) + -self

    def __mul__(self, other):
        o = I.of(other)
        pairs = [(a, b) for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        low = [directed(lambda: a * b, ROUND_FLOOR) for a, b in pairs]
        high = [directed(lambda: a * b, ROUND_CEILING) for a, b in pairs]
        return I(min(low), max(high))

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = I.of(other)
        if o.lo <= 0 <= o.hi:
            raise ArithmeticError('interval division by zero')
        inv = I(directed(lambda: Decimal(1) / o.hi, ROUND_FLOOR),
                directed(lambda: Decimal(1) / o.lo, ROUND_CEILING))
        return self * inv

    def log(self):
        if self.lo <= 0:
            raise ArithmeticError('nonpositive logarithm')
        with localcontext() as c:
            c.prec = PREC
            # Decimal.ln is correctly rounded, ROUND_HALF_EVEN irrespective of c.
            low, high = self.lo.ln(), self.hi.ln()
            return I(low.next_minus(), high.next_plus())

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError('negative square root interval')
        if self.lo == self.hi == 0:
            return I.of(0)
        with localcontext() as c:
            c.prec = PREC
            return I(self.lo.sqrt().next_minus(), self.hi.sqrt().next_plus())

    def sign(self):
        if self.lo == self.hi == 0:
            return 0
        if self.lo > 0:
            return 1
        if self.hi < 0:
            return -1
        raise ArithmeticError(f'unresolved sign [{self.lo},{self.hi}]')

    def mid(self):
        # Exact midpoint of finite decimal endpoints, independent of Context.
        left,right=self.lo.as_tuple(),self.hi.as_tuple()
        exponent=min(left.exponent,right.exponent)
        def integer(t):
            value=int(''.join(map(str,t.digits)) or '0')
            return (-value if t.sign else value)*10**(t.exponent-exponent)
        value=integer(left)+integer(right)
        if value%2:value*=5;exponent-=1
        else:value//=2
        if value==0:return Decimal(0)
        digits=tuple(map(int,str(abs(value))))
        answer=Decimal((int(value<0),digits,exponent))
        if not self.lo<=answer<=self.hi:raise ArithmeticError('midpoint outside certificate')
        return answer

    def export(self):
        return str(self.mid())

    def bounds(self):
        return [str(self.lo), str(self.hi)]


def total(values):
    return sum(values, I.of(0))


@lru_cache(maxsize=16384)
def log_ratio(a, b, prec):
    """Certified ln(a/b), a,b are exact Fractions (not rounded quotient)."""
    global PREC
    prior = PREC
    try:
        PREC = prec
        if a == b:
            return I.of(0)
        return I.of(a / b).log()
    finally:
        PREC = prior


def compare_cost(m, f, g):
    """Sign of H_m(f)-H_m(g); exact equality only for identical levels."""
    m, f, g = map(fraction, (m, f, g))
    if f == g:
        return 0
    q = m * (1 / f - 1 / g)
    global PREC
    prior = PREC
    try:
        for p in (64, 96, 160, 256, 512):
            PREC = p
            delta = I.of(q) + log_ratio(f, g, p)
            if delta.lo > 0:
                return 1
            if delta.hi < 0:
                return -1
        raise ArithmeticError('unresolved rational-logarithmic ordering')
    finally:
        PREC = prior


def loss(y, f):
    y, f = fraction(y), fraction(f)
    if y <= 0 or f <= 0:
        raise ValueError('positive loss inputs required')
    z = y / f
    if z == 1:
        return I.of(0)
    return I.of(z - 1) - log_ratio(z, Fraction(1), PREC)


def gain(y, w, r):
    y, w, r = map(fraction, (y, w, r))
    if w == r:
        return I.of(0)
    return I.of(y * (1 / w - 1 / r)) + log_ratio(w, r, PREC)
