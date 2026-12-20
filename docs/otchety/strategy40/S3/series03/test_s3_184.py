from nightcheck import check,sample
import numpy as np


def market():
    d=sample()
    d['fresh'][:] = d['passed'][:] = True
    d['k'][:] = False
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    return d


def test_future():
    check(184,sample())


def test_single_step():
    d=market()
    d['hh'][14,3]=1
    d['c'][14,3]=150
    r,m,t = check(184,d)
    assert r['D'][15,3] and not r['A'][15,3]


def test_two_completed():
    d=market()
    d['k'][[12,14],3]=True
    d['c'][12:14,3]=110
    d['c'][14:,3]=120
    d['c'][10,3]=80
    d['hh'][15,3]=1
    assert check(184,d)[0]['C'][16,3]
    d['k'][15,3]=True
    assert not check(184,d)[0]['C'][16,3]


def test_common_step():
    d=market()
    d['c'][13:] = 110
    d['c'][13:,3] = 160
    d['c'][14,4] = 140
    d['hh'][14,3:5] = [1,.99]
    r,m,t = check(184,d)
    assert r['B'][15,4] and r['E'][15,3]
