from nightcheck import check,sample
import numpy as np


def test_future():
    d=sample()
    check(169,d)
    d['hour_o'][40:52,0] = np.nan
    check(169,d)


def test_age():
    d = sample()
    d['passed'][:] = d['fresh'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_o'][11,0,0] = 105
    d['hour_c'][11,8,1] = 110
    d['hour_o'][12,0,3] = 115
    d['hour_c'][12,8,1] = d['hour_o'][12,0,1] = 110
    d['hour_o'][13,0,4] = 120
    d['hour_c'][13,8,1] = d['hour_o'][13,0,1] = 110
    d['hour_c'][14,8,5] = 125
    r,m,t = check(169,d)
    assert t['C'][13,0] and t['C'][14,0] and t['lift'][15,0]
    assert m['A'][13] and not m['D'][13]
