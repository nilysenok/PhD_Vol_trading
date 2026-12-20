import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(307,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(307,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_two():
    d=uniform()
    d['c'][13:18,0]=[99,101,102,103,104]
    d['fresh'][15,0]=False
    assert list(example(d,'A',ev)['reasons'][14:19,0])==[1,2,0,0,3]
    assert example(d,'D',ev)['reasons'][15,0]==3


def test_rank():
    d=uniform()
    d['hh'][13,1]=.91
    d['hh'][14,1]=.90
    d['c'][13:17,0]=[101,102,101,102]
    assert list(example(d,'B',ev)['reasons'][14:18,0])==[1,2,0,3]
    assert example(d,'E',ev)['reasons'][15,0]==3


def test_support():
    d=uniform()
    d['hour_o'][13,0,0]=99
    d['c'][13,0]=98
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    assert example(d,'F',ev)['reasons'][15,0]==3
    d['hour_o'][13,0,0]=100
    assert not example(d,'C',ev)['reasons'].any()
