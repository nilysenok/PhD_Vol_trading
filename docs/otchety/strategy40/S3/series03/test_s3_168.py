import numpy as np
from nightcheck import check,sample


def test_future():
    d = sample()
    check(168,d)
    d['hour_o'][:] = np.nan
    r,m,s = check(168,d)
    assert all(m[k].sum()==1 for k in 'ABCDEF')


def test_meeting():
    d = sample()
    d['fresh'][:] = d['passed'][:] = True
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_o'][12,0,1] = 110
    d['hour_c'][12,8,2] = 110
    d['hour_o'][13,0,3] = 120
    d['hour_c'][13,8,3] = 150
    r,m,t = check(168,d)
    assert not m['A'][13] and m['A'][14] and not m['A'][15]
    assert t['A'][14,3]


def test_missed_return():
    d = sample()
    d['fresh'][:] = d['passed'][:] = True
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_o'][12,0,1] = 110
    d['hour_c'][12,8,1] = 120
    d['hour_o'][13,0,0] = 110
    d['hour_c'][13,8,0] = 130
    d['hour_c'][13,8,1] = np.nan
    r,m,t = check(168,d)
    assert t['try'][14,0] and not m['C'][14]
    d['hour_c'][12:14,8,1] = 100
    d['hour_o'][13,0,1] = 99
    r,m,t = check(168,d)
    assert t['drop'][14,1] and not t['B'][15,1]
