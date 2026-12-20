import numpy as np
from checkday3 import tape,verify


def test_future():
    d = tape()
    verify(156,d)
    d['fresh'][:,3:] = False
    r,m = verify(156,d)
    assert m['A'].sum()==m['C'].sum()==1


def test_exit():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    d['hh'][13:,4] = 1
    d['c'][13,:3] = [95,101,110]
    assert all(verify(156,d)[1][k][14] for k in 'ABC')
    d['c'][13,1] = 100
    assert not verify(156,d)[1]['C'][14]
    d['fresh'][12,3] = False
    r,m = verify(156,d)
    assert not m['A'][14] and not m['C'][14] and m['B'][14]
