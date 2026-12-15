"""Algebraically exact scalar optimizations for artificial S replay."""
from fractions import Fraction as F
from functools import lru_cache
import fit
from state import g


def exact_market(new, old):
    assert len(new) == len(old) == 22 and min(new + old) > 0
    mean = sum(new, F(0)) / 22
    oldmean = sum(old, F(0)) / 22
    tau = sum((x - 1 for x in new if x > 1), F(0)) / 22
    selected = [x for x in old if mean * x > oldmean]
    fixed = (mean * sum(selected, F(0)) / oldmean - len(selected)) / 22
    return {'T_S': g(tau - fixed), 'T_M': g(mean), 'T_F': g(fixed),
            'tau': tau, 'fixed': fixed, 'mean': mean}


def enable_pure_moment_cache():
    original = fit.moments
    cached = lru_cache(maxsize=4096)(lambda values: original(values))
    fit.moments = lambda errors: cached(tuple(errors[-22:]))
    return cached
