from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    verify(153,d)
    d['k'][:] = False
    r,m = verify(153,d)
    assert m['C'].sum()==1
    assert np.array_equal(m['H'],m['B'])
    assert not r['B'][np.where(m['B'])[0][1:]].any()


def test_both_barriers():
    d = tape()
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = .8
    d['c'][:] = 100
    d['passed'][11,0] = d['k'][11,0] = False
    r,m = verify(153,d)
    assert m['C'][13] and r['C'][13,0] and m['D'][13] and not m['A'][13]
    d['passed'][12,0] = False
    assert not verify(153,d)[1]['C'][13:15].any()
    d['fresh'][12,0] = False
    assert not verify(153,d)[1]['C'][13:15].any()
