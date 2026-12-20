import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(295,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(295,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_top():
    d=uniform()
    d['passed'][20,0]=False
    assert list(example(d,'A',ev)['reasons'][21:23,0])==[1,3]
    assert not example(d,'A',[(20,[0])])['reasons'].any()


def test_lost():
    d=uniform()
    d['c'][19,0]=103
    d['c'][22,0]=103
    assert list(example(d,'B',ev)['reasons'][21:24,0])==[1,2,3]
    d['fresh'][19,0]=False
    assert not example(d,'B',ev)['reasons'].any()


def test_last_assignment():
    d=uniform()
    d['c'][16,0]=102
    d['c'][19,0]=103
    d['c'][21:23,0]=[103,104]
    assert list(example(d,'C',ev+[(17,[0]),(20,[0])])['reasons'][21:24,0])==[1,2,3]
    assert not example(d,'C',ev)['reasons'].any()
