from nightcheck import check,sample
import numpy as np


def test_future():
    check(174,sample())


def test_independent():
    d=sample()
    d['fresh'][:] = d['passed'][:] = True
    d['c'][:] = 100
    d['k'][:] = False
    d['k'][:,0] = True
    d['hh'][:] = .1
    d['hh'][:,:3] = [.95,.9,.8]
    d['hh'][14,:5] = [.6,.9,.8,1,.65]
    d['k'][13:,4] = True
    d['c'][14,3:5] = [130,110]
    r,m,v = check(174,d)
    assert r['A'][15,3] and r['C'][15,3] and r['B'][15,0]
    assert not r['A'][15,4]
    d['c'][14,4] = 95
    d['hh'][13,0] = .6
    d['hh'][13,4] = .65
    r,m,v = check(174,d)
    assert r['B'][15,3] and r['A'][15,0] and r['C'][15,0]
    assert r['F'][15,3] and r['D'][15,3]
    d['passed'][14,4] = False
    r,m,v = check(174,d)
    assert r['B'][15,0] and r['E'][15,3]
