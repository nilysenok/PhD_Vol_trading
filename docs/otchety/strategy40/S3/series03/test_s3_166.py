from nightcheck import sample,check
import numpy as np


def test_future():
    check(166,sample())


def test_initial_jump():
    d = sample()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    for k in ('c','hour_c','hour_o'):
        d[k][:] = 100
    d['hh'][12:,6] = 1
    d['hour_o'][12,0,6] = 125
    d['c'][12,6] = d['hour_c'][12,8,6] = 110
    d['c'][13,6] = d['hour_c'][13,8,6] = 125
    r,m,t = check(166,d)
    assert not r['A'][13,6] and r['D'][13,6]
    assert not r['C'][13,6] and r['C'][14,6] and t['release'][14,6]
    d['hour_o'][12,0,6] = np.nan
    assert check(166,d)[2]['missing'][13,6]
