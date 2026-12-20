from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    verify(160,d)
    d['fresh'][:17,3:] = False
    verify(160,d)


def test_pullback():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    d['hh'][12:,6] = 1
    d['hh'][12:,7] = .95
    d['c'][11,6] = 120
    d['c'][12:16,6] = [110,95,110,121]
    r,m = verify(160,d)
    assert not r['A'][13,6] and r['A'][13,7] and r['A'][16,6]
    assert not r['B'][13,6] and r['B'][14,1] and not r['B'][14,6]
    assert r['C'][13,6] and not r['C'][14,7] and r['C'][15,7]
    d['c'][13,6] = 111
    r,m = verify(160,d)
    assert r['B'][14,6] and not r['B'][14,1]
