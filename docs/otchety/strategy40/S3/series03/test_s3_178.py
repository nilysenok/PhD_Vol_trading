import numpy as np
from nightcheck import check,sample


def market():
    d=sample()
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    return d


def test_future():
    check(178,sample())


def test_recovery():
    d = market()
    d['c'][12:14,:3] = 90
    d['c'][12,3] = 70
    d['c'][13,3] = 80
    d['c'][8,3] = 50
    d['hh'][13,3] = 1
    r,m,t = check(178,d)
    assert not m['A'][15] and t['C'][14,3]==2 and not r['C'][14,3]
    d['c'][14,1:3] = 92
    assert check(178,d)[1]['A'][15]


def test_protect():
    d=market()
    d['c'][12:14,:2]=90
    d['c'][13,3]=130
    d['hh'][13,3]=1
    r,m,t=check(178,d)
    assert r['B'][14,2] and not r['E'][14,2]
    d['k'][13,2]=False
    assert not check(178,d)[0]['B'][14,2]
