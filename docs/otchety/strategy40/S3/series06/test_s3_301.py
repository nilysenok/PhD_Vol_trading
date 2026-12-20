import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(301,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(301,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_fall():
    d=uniform()
    d['c'][12:16,0]=[102,100,101,102]
    d['hour_o'][14,0,0]=101
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['fresh'][12,0]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_midpoint():
    d=uniform()
    d['c'][12:18,0]=[102,106,104,102,104,105]
    assert list(example(d,'B',ev)['reasons'][15:19,0])==[0,1,2,3]


def test_two():
    d=uniform()
    d['c'][12:17,0]=[105,101,99,106,107]
    assert list(example(d,'C',ev)['reasons'][15:18,0])==[1,2,3]
    d['c'][14,0]=100
    assert not example(d,'C',ev)['reasons'].any()
