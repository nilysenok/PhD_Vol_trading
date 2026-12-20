import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(278,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(278,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_best():
    d=uniform()
    d['hour_c'][12,1,0]=120
    d['hour_c'][12,2,0]=104
    d['hour_c'][12,-1,0]=102
    d['hour_c'][13,0,0]=104
    assert list(example(d,'A',ev)['reasons'][13:15,0])==[1,3]
    assert example(d,'A',ev,(1,2))['reasons'][14,0]==2


def test_all_after():
    d=uniform()
    d['hour_c'][12,6:,0]=[104,99,98]
    d['hour_c'][13,-1,0]=104
    assert list(example(d,'B',ev)['reasons'][13:15,0])==[1,3]
    d['hour_c'][12,7,0]=100
    assert not example(d,'B',ev)['reasons'].any()


def test_single_session():
    d=uniform()
    d['hour_c'][12:16,-1,0]=[104,101,104,105]
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_c'][13,-1,0]=106
    assert not example(d,'C',ev)['reasons'].any()
