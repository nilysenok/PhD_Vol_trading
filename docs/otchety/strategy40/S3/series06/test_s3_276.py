import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(276,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(276,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_cross():
    d=uniform()
    d['hour_c'][12,3,0]=101
    d['hour_o'][12,4,0]=99
    d['hour_c'][13,0,0]=102
    assert list(example(d,'A',ev)['reasons'][13:15,0])==[1,3]
    assert example(d,'A',ev,(1,2))['reasons'][14,0]==2
    d['hour_c'][12,3,0]=np.nan
    assert not example(d,'A',ev)['reasons'].any()


def test_pressure():
    d=uniform()
    d['hour_o'][12,4:6,0]=99
    d['hour_c'][12,-1,0]=101
    assert list(example(d,'B',ev)['reasons'][13:15,0])==[1,3]
    d['hour_o'][12,5,0]=100
    d['hour_o'][12,6,0]=99
    assert not example(d,'B',ev)['reasons'].any()


def test_last():
    d=uniform()
    d['hour_c'][12,6,0]=101
    d['hour_c'][13,6:,0]=[99,100,101]
    assert list(example(d,'C',ev)['reasons'][13:15,0])==[1,3]
    d['hour_c'][13,7,0]=101
    assert example(d,'C',ev)['reasons'][14,0]==2
