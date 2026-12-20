from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    d['passed'][12::9] = False
    r,m = verify(157,d)
    from dated148 import schedule
    ref = schedule(148,d)
    np.testing.assert_array_equal(r['D'],ref[0]['B'])
    np.testing.assert_array_equal(m['D'],ref[1]['B'])


def test_refill():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['k'][:] = False
    d['hh'][:] = .8
    d['c'][:] = 100
    d['passed'][12] = False
    d['passed'][13,8:] = False
    d['k'][13,1:3] = True
    d['k'][14,1:3] = True
    r,m = verify(157,d)
    assert not r['A'][14].any() and r['A'][15].sum()==3
    assert r['B'][14].sum()==3 and r['C'][14].sum()==1 and r['C'][14,1]
    assert r['C'][15].sum()==3 and not r['E'][13].any() and r['D'][13].sum()==3
    d['fresh'][12,2] = False
    d['k'][14,1] = False
    r,m = verify(157,d)
    assert not r['B'][14].any() and not r['C'][15].any()
