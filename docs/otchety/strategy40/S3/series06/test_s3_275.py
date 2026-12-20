import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(275,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(275,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_fall():
    d=uniform()
    d['hour_o'][12,0,0]=90
    d['hour_c'][12,8,0]=102
    d['hour_o'][13,0,0]=99
    d['hour_c'][14,8,0]=103
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    d['hour_o'][13,0,0]=np.nan
    assert not example(d,'A',ev)['reasons'][14,0]


def test_gap():
    d=uniform()
    d['hour_o'][13:16,0,0]=[102,101,103]
    d['hour_c'][13,8,0]=99
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]


def test_twice():
    d=uniform()
    d['hour_o'][[13,15,17],0,0]=99
    d['hour_c'][[13,15,17],8,0]=[98,98,101]
    assert list(example(d,'C',ev)['reasons'][16:19,0])==[1,2,3]
    d['hour_c'][13,8,0]=99
    assert not example(d,'C',ev)['reasons'].any()
