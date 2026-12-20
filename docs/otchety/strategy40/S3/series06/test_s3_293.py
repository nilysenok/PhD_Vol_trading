import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(293,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(293,d,data(d),(r,m),k,lag)


ev=[(12,[2])]


def test_original():
    d=uniform()
    d['c'][12,1]=101
    d['c'][12,2]=99
    assert list(example(d,'A',ev)['reasons'][13:15,2])==[1,3]
    d['c'][11,3]=102
    assert example(d,'A',ev)['reasons'][13,2]==1
    d['c'][12,2]=100
    d['c'][13,2]=99
    assert not example(d,'A',ev)['reasons'].any()


def test_shared():
    d=uniform()
    d['c'][12,1]=101
    d['hh'][12,1]=.91
    assert list(example(d,'B',ev)['reasons'][13:15,2])==[1,3]
    d['fresh'][13,1]=False
    assert example(d,'B',ev)['reasons'][14,2]==2


def test_swap():
    d=uniform()
    d['c'][11,1]=101
    d['hh'][12,1]=.91
    assert list(example(d,'C',ev)['reasons'][13:15,2])==[1,3]
    d['hh'][12,3]=.92
    assert not example(d,'C',ev)['reasons'].any()
