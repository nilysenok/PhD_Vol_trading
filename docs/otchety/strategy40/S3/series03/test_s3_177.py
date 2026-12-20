import numpy as np
from nightcheck import check,sample


def test_future():
    check(177,sample())


def test_return():
    d=sample()
    d['fresh'][:] = d['k'][:] = d['passed'][:] = True
    d['hour_c'][:] = d['hour_o'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    d['hour_o'][11,6,3] = np.nan
    d['hh'][13,3] = 1
    d['c'][13,3] = 125
    d['hh'][14,4] = 1
    d['c'][14,4] = 130
    d['hh'][17,3] = 1
    d['c'][17,3] = 99
    r,m,t = check(177,d)
    assert r['A'][14,3] and not r['D'][14,3]
    assert r['F'][18,3] and not r['C'][18,3]
    d['hh'][16,3]=1
    r,m,t = check(177,d)
    assert r['C'][18,3]
