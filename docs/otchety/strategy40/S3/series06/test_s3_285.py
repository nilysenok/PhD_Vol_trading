import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(285,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(285,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_top_pace():
    d=uniform()
    d['c'][13:15,0]=99
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['hh'][13,0]=.5
    assert not example(d,'A',ev)['reasons'].any()


def test_order():
    d=uniform()
    d['hh'][13,0]=.8
    d['c'][15,0]=99
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]
    d=uniform()
    d['c'][13,0]=99
    d['hh'][14,0]=.8
    assert list(example(d,'B',ev)['reasons'][14:16,0])==[1,3]


def test_competitor():
    d=uniform()
    d['c'][12:14,0]=[101,101]
    d['c'][12:15,1]=[103,99,103]
    d['c'][13:15,2]=[101,102]
    assert list(example(d,'C',[(12,[2])])['reasons'][13:16,2])==[1,2,0]
    d['hh'][14,2]=.91
    assert list(example(d,'C',[(12,[2])])['reasons'][13:16,2])==[1,2,3]
    d['fresh'][13,0]=False
    assert example(d,'C',[(12,[2])])['reasons'][15,2]==0
