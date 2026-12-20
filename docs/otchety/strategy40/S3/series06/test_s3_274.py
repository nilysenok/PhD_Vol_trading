import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(274,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(274,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_cross():
    d=uniform()
    d['c'][12:16,0]=[101,100.05,100.16,101]
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['c'][13,0]=99
    assert not example(d,'A',ev)['reasons'][14,0]
    assert example(d,'B',ev)['reasons'][14,0]==1


def test_full():
    d=uniform()
    d['c'][12:14,0]=[101,99]
    d['hour_c'][14:16,:,0]=101
    assert example(d,'B',ev)['reasons'][15,0]==3
    assert example(d,'B',ev,(1,2))['reasons'][16,0]==3


def test_high():
    d=uniform()
    d['c'][12:16,0]=[101,101.05,101.9,103]
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['c'][13,0]=102
    assert not example(d,'C',ev)['reasons'].any()
