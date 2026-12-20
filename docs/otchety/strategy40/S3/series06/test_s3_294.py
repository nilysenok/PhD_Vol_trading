import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(294,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(294,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_short_week():
    d=uniform()
    d['week'][18:]+=1
    d['c'][15:20,0]=[101,102,100,101,102]
    assert list(example(d,'A',ev)['reasons'][18:21,0])==[1,2,3]
    assert not example(d,'A',[(15,[0])])['reasons'][18,0]


def test_gap():
    d=uniform()
    d['hour_o'][15,0,0]=99
    assert list(example(d,'B',ev)['reasons'][16:18,0])==[1,3]
    d['fresh'][11,0]=False
    assert not example(d,'B',ev)['reasons'].any()


def test_both():
    d=uniform()
    d['c'][15:19,0]=[101,99,100,101]
    assert list(example(d,'C',ev)['reasons'][17:20,0])==[1,2,3]
    d['hour_o'][15,0,0]=d['hour_c'][15,0,0]=np.nan
    assert not example(d,'C',ev)['reasons'].any()
