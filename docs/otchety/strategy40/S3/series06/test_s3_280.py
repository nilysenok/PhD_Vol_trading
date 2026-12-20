import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(280,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(280,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_first():
    d=uniform()
    d['c'][12:17,0]=[101,102,102,102,103]
    assert list(example(d,'A',ev)['reasons'][15:18,0])==[1,2,3]
    d['c'][12,0]=100
    assert not example(d,'A',ev)['reasons'].any()


def test_gap():
    d=uniform()
    d['c'][12:21,0]=[102,101,103,101,104,101,101,105,106]
    a=example(d,'B',ev)
    assert a['reasons'][16,0]==1 and a['reasons'][21,0]==3
    d['fresh'][13,0]=False
    assert not example(d,'B',ev)['reasons'].any()


def test_major():
    d=uniform()
    d['c'][13,0]=101
    d['hour_o'][13,0,0]=103
    d['hour_c'][13,1:6,0]=102
    d['hour_c'][13:15,8,0]=101
    assert list(example(d,'C',ev)['reasons'][14:16,0])==[1,3]
    d['hour_o'][13,2,0]=np.nan
    assert not example(d,'C',ev)['reasons'].any()
