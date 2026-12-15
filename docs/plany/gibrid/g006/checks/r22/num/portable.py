"""Portable guaranteed numbers. No file or historical input access."""
from fractions import Fraction as F
import hashlib
import json
import math
import struct
from mpmath import iv

PRECISIONS = (96, 192, 384, 768)


class Stop(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode() + b'\n'


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def frac(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Stop('nonfinite RN64 input')
        return F.from_float(value)
    return F(value)


def text(value):
    value = frac(value)
    return f'{value.numerator}/{value.denominator}'


def read_frac(value):
    result = F(value)
    if text(result) != value:
        raise Stop('noncanonical rational')
    return result


def bounds(value):
    out = []
    for sign, mantissa, exponent, bits in value._mpi_:
        if bits < 0:
            raise Stop('nonfinite interval endpoint')
        out.append(F((-1)**sign * mantissa) * F(2)**exponent)
    return tuple(out)


def I(value):
    value = frac(value)
    return iv.mpf(value.numerator) / value.denominator


def pack(value):
    lo, hi = bounds(value)
    if lo > hi:
        raise Stop('reversed interval')
    return dict(lo=text(lo), hi=text(hi))


def unpack(value):
    lo, hi = read_frac(value['lo']), read_frac(value['hi'])
    if lo > hi:
        raise Stop('reversed interval')
    return I(lo) + iv.mpf([0, 1]) * (I(hi) - I(lo))


def rational_interval(value):
    return dict(lo=text(value), hi=text(value))


def even(value):
    return struct.unpack('>Q', struct.pack('>d', value))[0] % 2 == 0


def round_certificate(value, exact=None):
    lo, hi = bounds(value)
    try:
        left, right = float(lo), float(hi)
    except OverflowError as error:
        raise Stop('RN64 overflow') from error
    if not math.isfinite(left) or not math.isfinite(right):
        raise Stop('RN64 overflow')
    if left.hex() == right.hex():
        return dict(saved=left.hex(), proof=dict(kind='interval_endpoints', interval=pack(value)))
    if exact is None:
        raise Stop('RN64 unresolved without equality witness')
    exact = frac(exact)
    if not lo <= exact <= hi or math.nextafter(left, math.inf) != right:
        raise Stop('invalid midpoint bracket')
    midpoint = (frac(left) + frac(right)) / 2
    if exact != midpoint:
        raise Stop('invalid midpoint equality witness')
    selected = left if even(left) else right
    return dict(saved=selected.hex(), proof=dict(kind='rational_tie',
        lower=left.hex(), upper=right.hex(), midpoint=text(midpoint),
        equality=text(exact), even=selected.hex(), interval=pack(value)))


def verify_round(cert):
    proof = cert['proof']
    exact = read_frac(proof['equality']) if proof['kind'] == 'rational_tie' else None
    expected = round_certificate(unpack(proof['interval']), exact)
    if expected != cert:
        raise Stop('corrupted rounding proof')


def normalized(terms, rhs=None):
    lhs = sum(terms, iv.mpf(0))
    rhs = iv.mpf(0) if rhs is None else rhs
    denominator = abs(rhs) + sum((abs(v) for v in terms), iv.mpf(0))
    lo, hi = bounds(denominator)
    denominator = I(1) if hi <= 1 else denominator if lo >= 1 else I(1) + iv.mpf([0, 1]) * (denominator - 1)
    residual = abs(lhs - rhs) / denominator
    if bounds(residual)[1] > F(1, 10**12):
        raise Stop('registered residual tolerance not certified')
    return dict(balance=pack(lhs - rhs), ratio=pack(residual))


def verify_overlap(first, second):
    a, b = read_frac(first['lo']), read_frac(first['hi'])
    c, d = read_frac(second['lo']), read_frac(second['hi'])
    if max(a, c) > min(b, d):
        raise Stop('disjoint guaranteed intervals')
