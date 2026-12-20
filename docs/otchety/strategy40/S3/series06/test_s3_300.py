import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(300,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(300,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_half():
    d=uniform()
    d['c'][12:16,0]=[104,101,104,106]
    d['hour_o'][14,0,0]=105
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_o'][14,0,0]=99
    assert example(d,'A',ev)['reasons'][15,0]==3


def test_recover():
    d=uniform()
    d['c'][12:16,0]=[102,100,100.2,100.21]
    d['hour_o'][14,0,0]=99
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_o'][14,0,0]=101
    d['c'][14:16,0]=[101,101.2]
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]


def test_cost():
    d=uniform()
    d['hour_k'][12,:2,0]=False
    d['hour_c'][12,2,0]=101
    d['hour_o'][12,4,0]=102
    d['c'][12,0]=99
    assert list(example(d,'C',ev)['reasons'][13:15,0])==[1,3]
    d['hour_o'][12,4,0]=101.5
    assert not example(d,'C',ev)['reasons'].any()
