import numpy as np
from nightcheck import check,sample


def market():
    d=sample()
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    return d


def test_future():
    check(185,sample())


def test_each():
    d=market()
    d['c'][13,:3]=120
    d['k'][13,1:]=False
    r,m,t=check(185,d)
    assert m['D'][14] and not m['A'][14]
    d['k'][13,1]=True
    assert check(185,d)[1]['A'][14]
    d['fresh'][11,2]=False
    assert not check(185,d)[1]['A'][14]


def test_majority():
    d=market()
    d['hh'][13,1]=1
    d['c'][13,1]=130
    d['fresh'][13,-1]=False
    d['k'][13,9:]=False
    r,m,t=check(185,d)
    assert r['F'][14,2] and not r['C'][14,2]
    d['k'][13,9]=True
    assert check(185,d)[0]['C'][14,2]


def test_ties():
    d=market()
    d['hh'][13,3]=1
    d['c'][13,3:5]=130
    r,m,t=check(185,d)
    assert r['E'][14,3] and r['B'][14,3]
