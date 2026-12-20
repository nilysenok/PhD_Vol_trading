"""Analytic planning calculations only. No inputs, data, trade engine or strategy imports."""

from functools import lru_cache
from math import ceil, comb, exp, sqrt
from statistics import NormalDist

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom

ND = NormalDist()
B = 10_000
CUTOFF = 4
GAMMA = 0.5772156649015329


def joint(p, r):
    """Probability that at least one of two independent halves fails."""
    return p + (1 - p) * r


def pass_chance(q):
    """Probability on a fresh Monte Carlo grid conditional on a fixed population."""
    return binom.cdf(CUTOFF, B, q)


def mass(target):
    """Largest failure mass achieving target chance of passing on a fresh grid."""
    if not 0 < target < 1:
        raise ValueError('target must be inside (0,1)')
    return float(beta.ppf(1 - target, CUTOFF + 1, B - CUTOFF))


def balanced(q):
    return q / (1 + sqrt(1 - q))


def clopper(k):
    if not 0 <= k <= B:
        raise ValueError('invalid count')
    lo = 0 if k == 0 else beta.ppf(.025, k, B + 1 - k)
    hi = 1 if k == B else beta.ppf(.975, k + 1, B - k)
    up = 1 if k == B else beta.ppf(.95, k + 1, B - k)
    return float(lo), float(hi), float(up)


def floor_mass(months, good):
    if months not in (48, 36) or not 0 <= good <= months:
        raise ValueError('unsupported block counts')
    return ((months - good) / months) ** (months // 3)


def required_positive(months, q):
    return next(g for g in range(months + 1) if floor_mass(months, g) <= q)


def model_one(draws, wins, ratio):
    """One signed month per disjoint triplet, all other monthly differences zero.

    Gains are +ratio, losses -1. Every circular three-month block carries one payoff.
    The finite support is enumerated by the number of favourable draws, with ties failing.
    """
    if not (0 <= wins <= draws and isinstance(ratio, int) and ratio > 0):
        raise ValueError('invalid episode model')
    cutoff = draws // (ratio + 1)
    return sum(comb(draws, j) * wins**j * (draws-wins)**(draws-j)
               for j in range(cutoff + 1)) / draws**draws


@lru_cache(maxsize=None)
def acceptance(ratio):
    p1 = np.array([model_one(16, i, ratio) for i in range(17)])
    p2 = np.array([model_one(12, i, ratio) for i in range(13)])
    return pass_chance(joint(p1[:, None], p2[None, :]))


def model_power(theta, ratio):
    """Probability over random episode signs AND an independent fresh Monte Carlo grid."""
    if not 0 <= theta <= 1:
        raise ValueError('invalid probability')
    h1 = binom.pmf(np.arange(17), 16, theta)
    h2 = binom.pmf(np.arange(13), 12, theta)
    return float(h1 @ acceptance(ratio) @ h2)


def required_theta(target, ratio):
    return brentq(lambda p: model_power(p, ratio) - target, 0, 1, xtol=1e-14)


def normal_design(total_power=.80, grid_power=.95):
    """Sufficient symmetric signal to noise in the known-sigma normal planning model."""
    if not 0 < total_power < grid_power < 1:
        raise ValueError('invalid power')
    z = ND.inv_cdf(1 - balanced(mass(grid_power)))
    t = ND.inv_cdf(sqrt(total_power / grid_power))
    return z, t, z + t


def dsr_penalty(n):
    if n < 2:
        raise ValueError('trial count')
    return ((1 - GAMMA) * ND.inv_cdf(1 - 1/n)
            + GAMMA * ND.inv_cdf(1 - 1/(n*exp(1))))


def main():
    print('failure, chance on a fresh grid')
    for p in (.0001, .0002, .0004, .0005, .001):
        print(p, pass_chance(p))
    print('count, CP 95% two-sided then one-sided upper')
    for k in (0, 1, 2, 4):
        print(k, *clopper(k))
    print('conditional chance, q, balanced half, necessary starts (one and balanced)')
    for chance in (.50, .80, .95):
        q = mass(chance)
        print(chance, q, balanced(q),
              [(required_positive(m, q), required_positive(m, balanced(q))) for m in (48, 36)])
    print('six isolated months each, upper bound')
    p = joint(floor_mass(48, 18), floor_mass(36, 18))
    print(p, pass_chance(p))
    print('ratio, theta 80, net premium per loss, power at 0.7 and 0.8, theta 95')
    for r in (1, 2, 3, 5, 10):
        theta = required_theta(.80, r)
        print(r, theta, theta*(r+1)-1, model_power(.7, r), model_power(.8, r),
              required_theta(.95, r))
    z, t, size = normal_design()
    print('normal two-stage bound', z, t, size)
    for n in (12, 16, 24, 36, 48, 60, 100):
        print(n, size / sqrt(n))
    for delta in (.25, .50, .75, 1, 1.5):
        print(delta, ceil((size / delta)**2))
    print('search and DSR benchmark multiplier')
    for n in (3584, 3590, 3704, 3710, 3824, 3830):
        print(n, dsr_penalty(n))
    print('264C independent illustration', joint(.04, .0656),
          'coincident rows', .04*.0656*B)
    print('relative MC std thresholds, q=.0004', [ceil((1-.0004)/(.0004*t*t))
                                                       for t in (.20,.10)])
    print('positive blocks necessary per half for q=.0004 on fresh grid',
          [required_positive(m, .0004) for m in (48,36)])
    print('slots, annual target %.1f%% with zero free-cash yield, mean net per slot' % 16.4)
    for count in (12, 24, 48, 96):
        print(count, 3 * 16.4 / count)
    print('margins versus levels', [x-y for x, y in zip((1.494, 30.67, -18.29, 53.51),
                                                         (.620, 16.4, -34.9, 51.60))])
    print('K0 equal-exposure extra (264C, pp)', .975 * 505.22/413.22)
    print('rate of return gap per full extra position in pp')
    for n in (12, 24, 48):
        print(n, (3 * .975 * 505.22 / 413.22) / n)


if __name__ == '__main__':
    main()
