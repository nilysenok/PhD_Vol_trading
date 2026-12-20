import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(299,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(299,d,data(d),(r,m),k,lag)


ev=[(12,[0,1]),(13,[0,1,2])]


def late():
    d=uniform()
    d['hour_k'][12,:8,0]=False
    d['c'][13,0]=99
    return d


def test_overpay():
    d=late()
    d['hour_o'][13,2,0]=101
    a=example(d,'A',ev)
    assert a['rolled'][117,0] and list(a['reasons'][14:16,0])==[1,3]
    assert not example(d,'A',ev[:1])['reasons'].any()


def test_below():
    d=late()
    d['hour_c'][12,8,0]=102
    d['c'][15,0]=101
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_o'][13,2,0]=d['hour_c'][13,2,0]=np.nan
    assert not example(d,'B',ev[:1])['reasons'].any()


def test_neighbour():
    d=late()
    d['c'][13,1]=99
    d['c'][15,1]=101
    assert list(example(d,'C',ev)['reasons'][14:17,1])==[1,2,3]
    assert not example(d,'C',ev[:1])['reasons'].any()


def test_unpriced():
    d=late()
    d['hour_c'][12,8,0]=102
    d['hour_o'][13,0,0]=d['hour_c'][13,0,0]=np.nan
    a=example(d,'B',ev[:1])
    assert a['expired'][117,0] and not a['rolled'].any() and not a['reasons'].any()
