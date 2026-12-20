import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(282,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(282,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_top():
    d=uniform()
    d['hh'][13:15,0]=.6
    a=example(d,'A',ev)
    assert list(a['reasons'][14:17,0])==[1,2,3]
    d['fresh'][12,0]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_overtake():
    d=uniform()
    d['hh'][13,0]=.8
    d['hh'][14,0]=d['hh'][14,1]
    a=example(d,'B',ev)
    assert list(a['reasons'][14:17,0])==[1,2,3]
    d['fresh'][12,1]=False
    assert not example(d,'B',ev)['reasons'][14,0]


def test_last():
    d=uniform()
    d['c'][13,2]=101
    d['hh'][14:16,2]=.91
    d['fresh'][14,1]=False
    d['hh'][16,2]=.92
    assert list(example(d,'C',ev)['reasons'][14:18,2])==[1,2,0,3]
    assert not example(d,'C',[(12,[2])])['reasons'].any()
