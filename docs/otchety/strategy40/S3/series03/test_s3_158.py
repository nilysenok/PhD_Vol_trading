from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    d['passed'][10:15] = False
    r,m = verify(158,d)
    assert all(np.array_equal(v,m['H']) for v in m.values())


def test_chairs():
    d = tape()
    d['passed'][:] = d['fresh'][:] = True
    d['hh'][:] = np.linspace(.80,.10,17)
    d['c'][:] = 100
    for t,j in enumerate([1,4,5,2],12):
        d['hh'][t,j] = 1
        d['c'][t,j] = 110
    d['hh'][13,3] = d['hh'][14,3] = .90
    r,m = verify(158,d)
    assert np.array_equal(r['A'][12],r['A'][13])
    assert np.array_equal(r['E'][12],r['E'][13]) and np.array_equal(r['E'][14],r['H'][14])
    assert not r['C'][15,2] and np.array_equal(r['C'][16],r['H'][16])
    d['hh'][12,2] = 1
    verify(158,d)
