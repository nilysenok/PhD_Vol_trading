import numpy as np
from checkday3 import tape,verify
from detail3 import twice


def test_future():
    d = tape()
    verify(164,d)
    twice(164,d)
    d['k'][:] = False
    r,m,t = twice(164,d)
    assert not t['C'].any() and not t['A'].any()
    assert np.array_equal(r['H'],r['C'])


def test_remember():
    d = tape()
    d['c'][:] = 100
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    for t,j in enumerate((0,3,0,3),11):
        d['hh'][t,j] = 1
        d['c'][t,j] = 120
    d['hh'][12,4] = .98
    d['hh'][14,5] = .99
    r,m,t = twice(164,d)
    assert t['A'][15,3]==1 and r['A'][15,3]
    assert t['C'][15,3]==1
    d['k'][13,3] = False
    r,m,t = twice(164,d)
    assert not t['A'][15,3] and not r['A'][15,3]
