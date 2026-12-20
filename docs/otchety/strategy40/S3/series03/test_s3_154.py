from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    r,m = verify(154,d)
    for k,j in zip('ABC','DEF'):
        np.testing.assert_array_equal(r[k][12:-1],r[j][13:])
    assert np.array_equal(np.where(m['H'])[0][2::2],np.where(m['B'])[0][1:])


def test_timers():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = .8
    d['k'][:] = False
    d['c'][:] = 100
    for t,j in [(11,0),(14,3),(15,4),(16,5),(17,6)]:
        d['hh'][t,j] = 1
        d['c'][t,j] = 120
    d['k'][16,5] = True
    r,m = verify(154,d)
    assert np.where(m['A'])[0][:3].tolist()==[12,15,18]
    assert np.where(m['B'])[0][:3].tolist()==[12,16,18]
    assert np.where(m['G'])[0][:4].tolist()==[12,15,18,19]
    assert np.where(m['C'])[0].tolist()==[12,17]
