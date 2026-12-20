"""Recompute 124 simultaneous block statistics with signed, exact squared scores."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import sqrt

from .invariants import require, same_keys
from .periods import flag, number
from .universe import STAT_KEYS, YEARS


def ident(key):
    a,b,p,m = key
    return f'S6-06:{a}~{b}:{p}:{m}'


def quantize(value):
    return round(Fraction.from_float(number(value)) * 10**12)


def annual(omissions):
    out = {}
    for stat in STAT_KEYS:
        vector = []
        active = YEARS[stat[2]]
        for year in range(2015, 2022):
            row = omissions[(*stat,'Y',str(year))]
            require(flag(row['active']) == (year in active), 'year activity', stat, year)
            if year in active:
                vector.append(quantize(row['effect']))
            else:
                require(row['effect']=='' or number(row['effect']) == 0, 'inactive year', stat, year)
                vector.append(0)
        out[stat] = tuple(vector)
    return out


def grouped(vector, grid):
    require(len(vector) == 7 and all(type(x) is int for x in vector), 'annual values')
    require(grid in ('B4','B7'), 'grid', grid)
    if grid == 'B7':
        return tuple(vector)
    return tuple(sum(vector[j:j+2]) for j in range(0,7,2))


def signed_square(u, d):
    require(type(u) is int and type(d) is int and d >= 0 and (d or not u), 'statistic',u,d)
    return Fraction(u * abs(u), d) if d else Fraction(0)


@dataclass(frozen=True)
class Vector:
    u: tuple
    d: int
    scores: tuple

    def displayed(self, mask):
        return self.u[mask] / sqrt(self.d) if self.d else None


def signs(blocks):
    # The first block varies fastest. Reversing the product is intentional.
    u = tuple(sum(x * z for x,z in zip(blocks, reversed(order)))
              for order in product((1,-1), repeat=len(blocks)))
    d = sum(x*x for x in blocks)
    return Vector(u, d, tuple(signed_square(x,d) for x in u))


@dataclass(frozen=True)
class Family:
    paths: dict
    leaders: tuple
    n: dict
    nmax: dict
    holm: dict


def reconstruct(annual_values, grid):
    same_keys(annual_values, STAT_KEYS, '124 hypotheses')
    keys = sorted(STAT_KEYS, key=ident)
    paths = {}
    for key in keys:
        v = annual_values[key]
        require(all(not x for y,x in enumerate(v,2015) if y not in YEARS[key[2]]),
                'active year outside part', key)
        paths[key] = signs(grouped(v, grid))
    size = 128 if grid == 'B7' else 16
    leaders = tuple(max(keys, key=lambda k:paths[k].scores[m]) for m in range(size))
    top = tuple(paths[key].scores[m] for m,key in enumerate(leaders))
    n, nmax = {}, {}
    for key, path in paths.items():
        n[key] = sum(v >= path.scores[0] for v in path.scores)
        nmax[key] = sum(v >= path.scores[0] for v in top)
        active = len(YEARS[key[2]]) if grid == 'B7' else 2
        step = size // (2**active)
        require(n[key] % step == 0 and step <= n[key] <= nmax[key] <= size,
                'grid support', key, step, n[key], nmax[key])
    holm, last = {}, 0
    for i, key in enumerate(sorted(keys, key=n.get)):
        last = min(size, max(last, (len(keys)-i) * n[key]))
        holm[key] = last
    require(set(holm.values()) == {size}, 'Holm resolution', grid)
    return Family(paths, leaders, n, nmax, holm)
