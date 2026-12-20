import numpy as np
from checkday3 import tape,verify


def test_future():
    d = tape()
    verify(162,d)
    d['passed'][:] = True
    verify(162,d)


def test_one():
    d = tape()
    d['fresh'][:] = d['passed'][:] = d['k'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    d['hh'][12,3:5] = [1,.99]
    d['hh'][13:,3:6] = [.98,.99,1]
    d['c'][12,0] = 90
    d['c'][12,3] = 115
    d['c'][13,3] = 120
    d["c"][13,0] = 89
    d['c'][13,5] = 130
    d['k'][13,0] = False
    r,m = verify(162,d)
    assert not r['C'][13,0] and r['D'][14,0]
    assert not r['A'][14,0] and not r['B'][14,0]
    d['k'][13,0] = True
    d['c'][13,0] = 110
    r,m = verify(162,d)
    assert r['A'][14,0] and r['B'][14,0]
