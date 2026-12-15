"""Small exact-expression DAG with outward-rounded interval evaluation."""
from dataclasses import dataclass, field
from fractions import Fraction
import math
import mpmath as mp
from _fraction_policy import bounded

PRECISIONS = (96, 192, 384, 768)


class NumericalStop(ArithmeticError):
    pass


@dataclass(frozen=True)
class Real:
    op: str
    args: tuple
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, '_hash', hash((self.op, self.args)))

    def __hash__(self):
        return self._hash

    @property
    def rational(self):
        return self.args[0] if self.op == 'q' else None

    def __add__(self, other):
        other = real(other)
        if (self.rational is not None and other.rational is not None
                and bounded(self.rational, other.rational, '+')):
            return real(self.rational + other.rational)
        if self == -other:
            return real(0)
        if self == real(0):
            return other
        if other == real(0):
            return self
        return Real('+', (self, other))

    __radd__ = __add__

    def __neg__(self):
        if self.rational is not None:
            return real(-self.rational)
        return self.args[0] if self.op == 'neg' else Real('neg', (self,))

    def __sub__(self, other):
        return self + -real(other)

    def __rsub__(self, other):
        return real(other) + -self

    def __mul__(self, other):
        other = real(other)
        if (self.rational is not None and other.rational is not None
                and bounded(self.rational, other.rational, '*')):
            return real(self.rational * other.rational)
        if self == real(0) or other == real(0):
            return real(0)
        if self == real(1):
            return other
        if other == real(1):
            return self
        return Real('*', (self, other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = real(other)
        if other == real(0):
            raise NumericalStop('exact division by zero')
        if (self.rational is not None and other.rational is not None
                and bounded(self.rational, other.rational, '/')):
            return real(self.rational / other.rational)
        if self == real(0):
            return self
        return Real('/', (self, other))

    def __rtruediv__(self, other):
        return real(other) / self

    def __abs__(self):
        if self.rational is not None:
            return real(abs(self.rational))
        return Real('abs', (self,))


def real(value):
    if isinstance(value, Real):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('nonfinite binary64 input')
        value = Fraction.from_float(value)
    return Real('q', (Fraction(value),))


def log(value):
    value = real(value)
    if value == real(1):
        return real(0)
    return Real('log', (value,))


def sqrt(value):
    value = real(value)
    q = value.rational
    if q is not None and q >= 0:
        n, d = math.isqrt(q.numerator), math.isqrt(q.denominator)
        if n*n == q.numerator and d*d == q.denominator:
            return real(Fraction(n, d))
    return Real('sqrt', (value,))


def maximum(left, right):
    left, right = real(left), real(right)
    if left == right:
        return left
    if left.rational is not None and right.rational is not None:
        return real(max(left.rational, right.rational))
    return Real('max', (left, right))


def total(values):
    values = list(map(real, values))
    if not values:
        return real(0)
    while len(values) > 1:
        values = [values[i]+values[i+1] if i+1 < len(values) else values[i]
                  for i in range(0, len(values), 2)]
    return values[0]


def mean(values):
    values = list(values)
    if values and all(real(x) == real(values[0]) for x in values):
        return real(values[0])
    return total(values)/len(values) if values else real(0)


def g(value):
    value = real(value)
    return value/(1+abs(value))


def ivmax(a, b):
    return mp.iv.mpf([max(a.a, b.a), max(a.b, b.b)])


def evaluate(expr, cache=None):
    expr = real(expr)
    cache = {} if cache is None else cache
    if expr in cache:
        return cache[expr]
    if expr.op == 'q':
        q = expr.rational
        value = mp.iv.mpf(q.numerator)/q.denominator
    else:
        args = [evaluate(x, cache) for x in expr.args]
        if expr.op == '+': value = args[0]+args[1]
        elif expr.op == '*': value = args[0]*args[1]
        elif expr.op == '/': value = args[0]/args[1]
        elif expr.op == 'neg': value = -args[0]
        elif expr.op == 'abs': value = abs(args[0])
        elif expr.op == 'log': value = mp.iv.ln(args[0])
        elif expr.op == 'sqrt': value = mp.iv.sqrt(args[0])
        elif expr.op == 'max': value = ivmax(*args)
        else: raise ValueError('unregistered expression')
    cache[expr] = value
    return value


def rn_interval(interval):
    def rounded(endpoint):
        sign, mantissa, exponent, _ = endpoint
        if not isinstance(exponent, int) or endpoint[3] < 0:
            raise NumericalStop('nonfinite interval endpoint')
        q = Fraction((-1 if sign else 1)*mantissa)
        q = q*2**exponent if exponent >= 0 else q/Fraction(2**(-exponent))
        return float(q)
    lo, hi = map(rounded, interval._mpi_)
    if lo == hi and math.isfinite(lo):
        return lo
    raise NumericalStop('RN64 not yet certified')


def rn64(expr):
    expr = real(expr)
    if expr.rational is not None:
        return float(expr.rational), {'method': 'exact rational RN-even'}
    for precision in PRECISIONS:
        mp.iv.dps = precision
        try:
            interval = evaluate(expr)
            rounded = rn_interval(interval)
            return rounded, {'method': 'outward interval RN-even',
                             'digits': precision, 'enclosure': str(interval)}
        except NumericalStop:
            pass
    raise NumericalStop('RN64 unresolved through 768 digits')


def solve(matrix, target):
    """Expression-valued elimination; SPD ridge matrices have positive pivots."""
    n = len(target)
    a = [[real(x) for x in row] + [real(y)] for row, y in zip(matrix, target)]
    if any(len(row) != n+1 for row in a):
        raise ValueError('linear system shape')
    for j in range(n):
        for i in range(j+1, n):
            factor = a[i][j]/a[j][j]
            for k in range(j+1, n+1):
                a[i][k] = a[i][k]-factor*a[j][k]
            a[i][j] = real(0)
    result = [real(0)]*n
    for i in range(n-1, -1, -1):
        result[i] = (a[i][n]-total(a[i][j]*result[j] for j in range(i+1, n)))/a[i][i]
    return result


def certify_equations(matrix, solution, target):
    last = None
    for precision in PRECISIONS:
        mp.iv.dps = precision
        cache, residuals = {}, []
        for row, y in zip(matrix, target):
            terms = [evaluate(real(a)*real(x), cache) for a, x in zip(row, solution)]
            yy = evaluate(y, cache)
            raw = sum(terms, mp.iv.mpf(0))-yy
            denominator = ivmax(mp.iv.mpf(1), abs(yy)+sum((abs(t) for t in terms), mp.iv.mpf(0)))
            residuals.append(abs(raw)/denominator)
        last = residuals
        if all(r.b <= mp.iv.mpf('1e-12').a for r in residuals):
            return {'digits': precision, 'residuals': [str(r) for r in residuals]}
    raise NumericalStop('linear-system residual not certified: '+str(last))
