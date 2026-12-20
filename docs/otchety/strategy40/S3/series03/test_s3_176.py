from nightcheck import check,sample
import numpy as np


def test_future():
    check(176,sample())


def test_independent():
    d=sample()
    d['fresh'][:] = d['passed'][:] = True
    d['c'][:] = 100
    d['k'][:] = False
    d['k'][:,0] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['hh'][9,0] = .10
    d['hh'][14,3] = 1
    d['c'][13,:2] = [115,110]
    d['c'][13,4] = 111
    d['c'][14,1] = 118
    d['c'][14,3] = 130
    r,m,t = check(176,d)
    assert m['C'][15] and not m['A'][15] and m['D'][15]
    assert m['E'][15] and m['B'][15]
    d['hh'][14,5] = 1
    r,m,t = check(176,d)
    assert not any(m[k][15] for k in 'ABCDEF')
