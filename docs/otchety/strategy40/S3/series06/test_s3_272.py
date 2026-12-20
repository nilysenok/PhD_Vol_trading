import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(272,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(272,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_two_prices():
    d=uniform()
    d['hour_o'][13,0,0]=102
    d['hour_c'][13,8,0]=99
    d['c'][15,0]=102
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_c'][13,8,0]=100
    assert not example(d,'A',ev)['reasons'].any()


def test_inside():
    d=uniform()
    d['hour_c'][12,2,0]=102
    d['hour_c'][13,1,0]=101
    d['c'][14,0]=103
    assert list(example(d,'B',ev)['reasons'][14:16,0])==[1,3]
    assert not example(d,'B',ev,(2,1))['reasons'].any()
    d['hour_o'][13,0,0]=np.nan
    assert not example(d,'B',ev)['reasons'].any()


def test_turn():
    d=uniform()
    d['hour_c'][13,6:,0]=[103,102,101]
    d['c'][14:16,0]=[103,104]
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_c'][13,0,0]=103
    assert not example(d,'C',ev)['reasons'].any()
