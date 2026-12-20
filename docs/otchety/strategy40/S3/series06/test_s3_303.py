import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(303,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(303,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_peak():
    d=uniform()
    d['hour_c'][13,8,0]=99
    d['c'][12:16,0]=[104,99,101,104]
    d['hour_o'][14,0,0]=102
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    assert example(d,'A',ev,(1,2))['reasons'][15,0]==3
    d['hour_c'][13,8,0]=d['hour_o'][13,8,0]=np.nan
    assert not example(d,'A',ev)['reasons'].any()


def test_sale():
    d=uniform()
    d['c'][13:16,0]=[99,100,101]
    d['hour_o'][14,:2,0]=[99,98]
    assert example(d,'B',ev)['reasons'][15,0]==3
    assert list(example(d,'B',ev,(1,2))['reasons'][14:17,0])==[1,2,3]


def test_morning():
    d=uniform()
    d['hour_c'][13,[0,8],0]=[102,99]
    d['hour_o'][14,0,0]=99
    d['c'][15,0]=102
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_o'][14,0,0]=99.01
    assert example(d,'C',ev)['reasons'][15,0]==3
