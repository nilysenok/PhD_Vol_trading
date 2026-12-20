from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    verify(159,d)
    d['passed'][:] = True
    d['fresh'][:] = True
    verify(159,d)


def test_return():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['hh'][12,0] = .10
    d['hh'][12,3] = d['hh'][14,2] = 1
    d['c'][:] = 100
    d['c'][12:14,0] = 110
    d['c'][12,3] = 120
    d['c'][14,0] = 111
    r,e = verify(159,d)
    for k in 'AB':
        assert not r[k][14,0] and r[k][15,0]
    assert not r['D'][15,0] and r['H'][14,0]
    d['hh'][13,3] = .89
    r,e = verify(159,d)
    assert not r['F'][14,0] and r['C'][14,0]
