import numpy as np
from nightcheck import check,sample


def initial():
    d=sample()
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    return d


def test_future():
    check(179,sample())


def test_prior():
    d=initial()
    d['hh'][12,1]=1.
    d['hh'][12,3]=.94
    d['c'][12,1]=120
    d['c'][12,2]=110
    r,m,t=check(179,d)
    assert t['A'][13,1] and not m['A'][13]
    assert t['B'][13,3] and r['B'][13,2]
    d['hh'][11,3]=.89
    d["hh"][11,1]=.1
    r,m,t=check(179,d)
    assert not t['B'][13].any() and t['E'][13].any()


def test_start():
    d=initial()
    d['hh'][13,3:5]=[1,.98]
    d['c'][13,3]=120
    d['k'][11,3:5]=False
    r,m,t=check(179,d)
    assert not m['C'][14] and m['F'][14]
    d['k'][12,4]=False
    assert check(179,d)[1]['C'][14]
    d['fresh'][11,3]=False
    assert not check(179,d)[1]['C'][14]
