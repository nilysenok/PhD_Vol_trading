import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(288,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(288,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2]),(14,[0,1,3])]


def test_assignment():
    d=uniform()
    d['c'][11,0]=101
    d['c'][13:16,0]=[99,100,101]
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['fresh'][11,0]=False
    assert not example(d,'A',ev)['reasons'][14,0]


def test_both():
    d=uniform()
    d['c'][12,0]=104
    d['c'][14:16,0]=[104,105]
    assert not example(d,'B',ev)['reasons'].any()
    assert list(example(d,'B',ev[:1]+[(14,[0,3,4])])['reasons'][14:17,0])==[1,2,3]


def test_return():
    d=uniform()
    d['c'][17,0]=102
    events=ev+[(16,[0,1,2])]
    assert list(example(d,'C',events)['reasons'][16:19,0])==[1,2,3]
    d['c'][13,0]=99
    assert not example(d,'C',events)['reasons'][16,0]
