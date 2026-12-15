"""R16 menu production, independent of targets and historical loaders."""
import math
from fractions import Fraction as Q
from numeric import binary, Expression

METHODS = ('W', 'L', 'R', 'A', 'H')
MENUS = ('M0', 'M1', 'M2', 'CI')
NAMES = ('E5', 'E22', 'E63', 'A1', 'A2', 'A3', 'H1', 'H2', 'H3')


def menu_values(estimates):
    if len(estimates) != 3:
        raise ValueError('three inputs required')
    e = tuple(float(x) for x in estimates)
    if any(not math.isfinite(x) or x <= 0 for x in e):
        raise ValueError('invalid E')
    a, b = binary(min(e)), binary(max(e))
    arithmetic = tuple(float(a + (b - a) * Q(j, 4)) for j in (1, 2, 3))
    inverse = tuple(float(1 / ((1 - Q(j, 4)) / a + Q(j, 4) / b)) for j in (1, 2, 3))
    values = e + arithmetic + inverse
    assert all(min(e) <= x <= max(e) for x in values)
    return {'M0': e, 'M1': values[:6], 'M2': values, 'CI': (min(e), max(e))}


def select(values, mean):
    """Unimodality leaves only the nearest distinct values bracketing m."""
    m = binary(mean)
    if m < 0:
        raise ValueError('negative m')
    first = {}
    for i, x in enumerate(values):
        q = binary(x)
        if q <= 0:
            raise ValueError('nonpositive action')
        first.setdefault(q, i)
    ordered = sorted(first)
    if m <= ordered[0]:
        best = ordered[0]
    elif m >= ordered[-1]:
        best = ordered[-1]
    elif m in first:
        best = m
    else:
        below = max(q for q in ordered if q < m)
        above = min(q for q in ordered if q > m)
        delta = Expression(m * (1 / above - 1 / below), {above / below: 1})
        sign = delta.sign()
        best = above if sign < 0 else below
        if sign == 0:
            best = min((below, above), key=first.get)
    return first[best], float(best)


def produce(estimates, means, active=True, private=None):
    if set(means) != set(METHODS):
        raise ValueError('five means required')
    if any(binary(v) < 0 for v in means.values()):
        raise ValueError('negative m')
    menus = menu_values(estimates)
    private = private or {r: bool(active) for r in METHODS}
    result, codes = {}, {}
    for menu in MENUS:
        result[menu], codes[menu] = {}, {}
        for r in METHODS:
            if active and not private[r] and means[r] != means['W']:
                raise ValueError('private fallback fails W identity')
            if not active:
                f, code = float(estimates[1]), 'E22' if menu != 'CI' else 'FALLBACK'
            elif menu == 'CI':
                a, b = menus[menu]
                m = float(means[r])
                f = min(b, max(a, m))
                code = 'LOW' if m < a else 'HIGH' if m > b else 'MID'
            else:
                index, f = select(menus[menu], means[r])
                code = NAMES[index]
            result[menu][r], codes[menu][r] = f, code
    return result, codes
