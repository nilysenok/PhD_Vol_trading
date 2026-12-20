from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    verify(155,d)
    d['fresh'][:] = False
    r,e = verify(155,d)
    assert all(v.sum()==1 for v in e.values())


def test_tie():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.8,.1,17)
    d['hh'][:,4] = 1
    d['hh'][11,2] = 1
    d['c'][:] = 100
    d['c'][[11,13,14],4] = 120
    d['hh'][14,8:10] = .95
    r,e = verify(155,d)
    assert e['B'][13] and not e['A'][13]
    assert e['A'][14] and not e['A'][15]
    assert e['C'][15] and not e['C'][14]
    d['c'][12,4] = 120
    assert not verify(155,d)[1]['A'][13:16].any()
