import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(279,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


def uniform():
    d=market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    return d


def example(d,k,events,lag=(1,1)):
    r,m = np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(279,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_down():
    d=uniform()
    d['c'][12:17,0]=[100,102,99,102,103]
    assert list(example(d,'A',ev)['reasons'][15:18,0])==[1,2,3]
    assert not example(d,'B',ev)['reasons'][15,0]
    d['fresh'][13,0]=False
    assert not example(d,'A',ev)['reasons'][15,0]


def test_retrace():
    d=uniform()
    d['c'][12:16,0]=[102,98,101,103]
    assert list(example(d,'B',ev)['reasons'][15:17,0])==[1,3]
    d['c'][14,0]=102
    assert not example(d,'B',ev)['reasons'][15,0]


def test_order():
    d=uniform()
    d['hour_c'][12,1,0]=108
    d['hour_c'][13,3:6,0]=[102,99,102]
    d['hour_c'][15,3:6,0]=[98,101,98]
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_c'][12,2,0]=108
    assert not example(d,'C',ev)['reasons'].any()
