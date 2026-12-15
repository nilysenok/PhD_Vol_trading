"""Pointwise R16 actions, independent of labels and training state."""
import math
from fractions import Fraction
from numeric import compare_cost, fraction

METHODS = ('W', 'L', 'R', 'A', 'H')
MENUS = ('M1', 'M2', 'CI')
KEY = ('branch', 'block', 'h', 'ticker', 'date')


def levels(e):
    if len(e) != 3 or not all(math.isfinite(x) and x > 0 for x in e):
        raise ValueError('three finite positive E required')
    a, b = min(map(fraction, e)), max(map(fraction, e))
    aa, hh = [], []
    for j in (1, 2, 3):
        t = Fraction(j, 4)
        aa.append(float(a + (b - a) * t))
        hh.append(float(1 / ((1 - t) / a + t / b)))
    m0 = tuple(e)
    return {'M0': m0, 'M1': m0 + tuple(aa), 'M2': m0 + tuple(aa + hh)}


def choose(m, menu):
    if not math.isfinite(m) or m < 0:
        raise ValueError('finite nonnegative mu required')
    best = 0
    for j in range(1, len(menu)):
        if compare_cost(m, menu[j], menu[best]) < 0:
            best = j
    return best, menu[best]


def continuous(m, e):
    if not math.isfinite(m) or m < 0:
        raise ValueError('finite nonnegative mu required')
    a, b = min(e), max(e)
    return ('LOW', a) if m < a else ('HIGH', b) if m > b else ('MID', m)


def issue(e, mu, active=True):
    if set(mu) != set(METHODS):
        raise ValueError('exactly five mu required')
    menus = levels(e)
    if not all(math.isfinite(x) and x >= 0 for x in mu.values()):
        raise ValueError('invalid mu')
    result = {}
    for menu in ('M0',) + MENUS:
        for method in METHODS:
            if not active:
                code, f = ('22' if menu != 'CI' else 'RETURN'), e[1]
            elif menu == 'CI':
                code, f = continuous(mu[method], e)
            else:
                j, f = choose(mu[method], menus[menu])
                code = ('5', '22', '63', 'A1', 'A2', 'A3', 'H1', 'H2', 'H3')[j]
            result[menu, method] = (code, f)
    return result


def validate_fallback(e, mu, codes):
    active = int(codes['active'])
    if active not in (0, 1):
        raise ValueError('active not binary')
    for method in METHODS:
        am = int(codes['active' + method])
        if am not in (0, 1) or am > active:
            raise ValueError('invalid method mask')
    if not active and any(x != e[1] for x in mu.values()):
        raise ValueError('global fallback must retain E22 mu')
    if active:
        for method in ('R', 'A', 'H'):
            if not int(codes['active' + method]) and mu[method] != mu['W']:
                raise ValueError('partial fallback must retain actual muW')
    return bool(active)
