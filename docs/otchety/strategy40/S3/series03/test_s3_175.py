from nightcheck import check,sample
import numpy as np


def test_future():
    check(175,sample())


def test_breadth():
    d=sample()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    d['k'][:] = False
    d['k'][:12,:10] = True
    d['k'][12:,3:10] = True
    d['k'][13,10] = d['k'][15,10] = d['k'][16,11] = True
    d['passed'][12:,15] = False
    d['hh'][12,3:5] = 1
    d['hh'][13,5] = 1
    r,m,t = check(175,d)
    assert not r['B'][13].any() and r['B'][14].sum()==1
    assert not m['B'][16] and t['B'][17,0]==2 and not m['E'][17]
    assert m['F'][13] and not m['C'][13] and m['C'][14]
