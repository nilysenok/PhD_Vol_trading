"""Exact rational part of the independent R22 interval projector."""
from fractions import Fraction as F
import math
from sympy import factorint


def rational(x):
    if isinstance(x, F):
        return x
    if isinstance(x, float):
        assert math.isfinite(x)
        return F.from_float(x)
    return F(x)


def dot(x, y, weights):
    return sum((a * b * w for a, b, w in zip(x, y, weights)), F(0))


def rational_basis(columns, weights):
    basis, norms = [], []
    for col in columns:
        v = list(col)
        for b, norm in zip(basis, norms):
            c = dot(v, b, weights) / norm
            v = [x - c * y for x, y in zip(v, b)]
        norm = dot(v, v, weights)
        assert norm >= 0
        if norm:
            basis.append(v)
            norms.append(norm)
    return basis, norms


def log_factors(value):
    value = rational(value)
    assert value > 0
    result = {}
    for number, sign in [(value.numerator, 1), (value.denominator, -1)]:
        factors = factorint(number)
        assert math.prod(int(p) ** int(e) for p, e in factors.items()) == number
        for p, exponent in factors.items():
            result[int(p)] = result.get(int(p), 0) + sign * int(exponent)
    return {p: F(e) for p, e in result.items() if e}


def subtract_scaled(left, right, c):
    out = dict(left)
    for prime, coefficient in right.items():
        out[prime] = out.get(prime, F(0)) - c * coefficient
    return {p: x for p, x in out.items() if x}


def canonical(b, x, mu, weights):
    a = [1 / u - 1 / v for u, v in zip(b, x)]
    columns = [[F(1)] * len(b), [v - u for u, v in zip(b, x)],
               a, [v * m for v, m in zip(a, mu)]]
    basis, norms = rational_basis(columns, weights)
    logs = [log_factors(u / v) for u, v in zip(b, x)]
    residual = [dict(row) for row in logs]
    for vector, norm in zip(basis, norms):
        coefficient = {}
        for row, v, w in zip(residual, vector, weights):
            for prime, c in row.items():
                coefficient[prime] = coefficient.get(prime, F(0)) + w * v * c / norm
        residual = [subtract_scaled(row, coefficient, v) for row, v in zip(residual, vector)]
    return {'a': a, 'logs': logs, 'basis': basis, 'norms': norms,
            'residual': residual, 'log_zero': not any(residual),
            'rank': len(basis) + int(any(residual))}
