import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(306,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(306,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_floor():
    d=uniform()
    d['c'][12:16,0]=[101,98,98,101]
    assert example(d,'A',ev)['reasons'][16,0]==3
    d['c'][14,0]=97
    assert example(d,'A',ev)['reasons'][16,0]==0
    assert example(d,'D',ev)['reasons'][16,0]==3
    assert example(d,'G',ev)['reasons'][15,0]==3


def test_rate():
    d=uniform()
    d['c'][12:14,0]=99
    d['passed'][13,0]=False
    assert example(d,'B',ev)['reasons'][15,0]==0
    d['fresh'][13,0]=False
    assert example(d,'B',ev)['reasons'][15,0]==3


def test_other():
    d=uniform()
    d['hh'][13,3]=.92
    d['hh'][14,2]=.91
    events=[(12,[0,1,2]),(14,[0,2])]
    assert example(d,'C',events)['reasons'][15,2]==0
    assert example(d,'F',events)['reasons'][15,2]==3
    d['hh'][13,3]=d['hh'][13,2]
    assert example(d,'C',events)['reasons'][15,2]==3
