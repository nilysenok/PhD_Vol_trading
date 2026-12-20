import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(298,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(298,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def late():
    d=uniform()
    d['hour_k'][12,:8,0]=False
    d['hour_c'][12,8,0]=101
    return d


def test_close():
    d=late()
    d['hour_c'][14,0,0]=102
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    assert example(d,'A',ev,(1,2))['reasons'][15,0]==2
    d['hour_o'][13,2,0]=101
    assert not example(d,'A',ev)['reasons'].any()


def test_excess():
    d=uniform()
    d['hour_o'][12,2,0]=102
    d['c'][13:16,0]=[103,101,102]
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]
    assert not example(d,'B',ev,(2,1))['reasons'].any()
    d['c'][13,0]=104
    assert not example(d,'B',ev)['reasons'].any()


def test_overnight():
    d=late()
    d['hour_o'][13,0,0]=102
    d['c'][14,0]=102
    for lag in ((1,1),(2,1)):
        assert list(example(d,'C',ev,lag)['reasons'][14:16,0])==[1,3]
    d['hour_c'][13,8,0]=102
    assert not example(d,'C',ev)['reasons'].any()


def test_decimals():
    d=uniform()
    d['hour_c'][12,0,0]=7200.1
    d['hour_o'][12,2,0]=7200.2
    d['c'][13,0]=7200.3
    assert not example(d,'B',ev)['reasons'].any()
    d['c'][13,0]=7200.29
    d['c'][14,0]=100.1
    assert list(example(d,'B',ev)['reasons'][14:16,0])==[1,3]
