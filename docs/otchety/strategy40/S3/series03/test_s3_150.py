from checkday3 import tape,verify
import numpy as np


def test_future():
    d = tape()
    r,e = verify(150,d)
    for k,j in zip('ABC','DEF'):
        np.testing.assert_array_equal(r[k][12:-1],r[j][13:])
        assert e[k].sum()-e[j].sum()==e[k][-1]


def test_same_and_divided():
    d = tape()
    for k in ('passed','fresh'):
        d[k][:] = True
    d['hh'][:] = .8
    d['c'][:] = 100
    d['hh'][11:14,0] = 1
    d['hh'][14:,1] = 1
    d['c'][12,2] = 120
    d['c'][14:16,1] = 110
    d['c'][16,3] = 125
    d['hh'][17,2] = 1
    d['hh'][17,1] = .7
    d['c'][17,2] = 140
    r,e = verify(150,d)
    assert e['H'][15] and not e['C'][15] and e['C'][18]
    assert e['F'][19]
    d['fresh'][:17,:] = False
    verify(150,d)
