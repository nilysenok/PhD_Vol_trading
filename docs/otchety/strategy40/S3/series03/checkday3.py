"""Prefix checks on synthetic prices. All current-day market columns are inaccessible."""
import numpy as np


def tape():
    n = 140
    rng = np.random.default_rng(150)
    shape = n,17
    hh = rng.integers(10,21,size=shape)/20.
    day = 100.+rng.integers(-20,21,size=shape)
    fresh = rng.random(shape)>.03
    return dict(c=day,hh=hh,k=rng.random(shape)>.4,passed=rng.random(shape)>.15,
                fresh=fresh,row=np.arange(n)>=12,week=np.arange(n)//5,month=np.arange(n)//20)


def verify(n,d,cuts=(12,13,16,30,57,104,121,139)):
    import flow3
    from dated148 import schedule
    reference = schedule(148,d)
    expected = schedule(n,d)
    for result,ref in zip(expected,reference):
        np.testing.assert_array_equal(result['H'],ref['C'])
    for i in cuts:
        short = {k:v[:i+1].copy() for k,v in d.items()}
        for k in ('fresh','k','hh','c','passed'):
            short[k][i] = 0
        actual = schedule(n,short)
        for group,comparison in zip(expected,actual):
            for key,arr in group.items():
                np.testing.assert_array_equal(arr[:i+1],comparison[key])
    return expected
