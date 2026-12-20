from nightcheck import sample,check
import numpy as np


def test_future():
    check(167,sample())


def test_wait():
    d = sample()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    for k in ('c','hour_c','hour_o'):
        d[k][:] = 100
    d['hh'][12:,6] = 1
    d['c'][12,6] = d['hour_c'][12,8,6] = 110
    d['hour_o'][12,0,6] = 120
    d['hour_o'][12,0,2] = 90
    d['hour_o'][14,0,6] = 105
    d['c'][14,6] = d['hour_c'][14,8,6] = 115
    r,m,t = check(167,d)
    assert not r['A'][13,6] and not r['A'][14,6] and r['A'][15,6] and r['D'][14,6]
    assert r['B'][14,2] and r['B'][15,6]
    d['hour_o'][12,0,2] = 130
    d['hour_o'][13,0,2] = 99
    r,m,t = check(167,d)
    assert r['C'][15,2] and r['F'][14,6]
