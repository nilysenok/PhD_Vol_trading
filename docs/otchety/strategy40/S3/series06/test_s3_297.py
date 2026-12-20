import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(297,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(297,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def gap(d,day,j=0):
    d['hour_o'][day,4,j]=d['hour_c'][day,4,j]=np.nan


def test_partial():
    d=uniform()
    gap(d,13)
    d['hour_c'][13,8,0]=99
    d['hour_c'][14,8,0]=101
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    d['hour_c'][13,8,0]=100
    gap(d,14)
    d['hour_c'][14,8,0]=99
    assert not example(d,'A',ev)['reasons'].any()


def test_gap():
    d=uniform()
    gap(d,12)
    d['hour_c'][12,3,0]=102
    d['hour_o'][12,5,0]=99
    d['hour_c'][14,4,0]=103
    assert list(example(d,'B',ev)['reasons'][13:16,0])==[1,2,3]
    d['hour_o'][12,4,0]=d['hour_c'][12,4,0]=102
    assert not example(d,'B',ev)['reasons'].any()


def test_neighbours():
    d=uniform()
    gap(d,13)
    d['hour_c'][13,8,0]=99
    d['hour_c'][14:16,8,:3]=101
    d['hour_c'][14,8,1]=100
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    gap(d,13,1)
    assert not example(d,'C',ev)['reasons'].any()


def test_across_sessions():
    d=uniform()
    d['hour_c'][12,7,0]=101
    d['hour_c'][12,8,0]=d['hour_o'][12,8,0]=np.nan
    d['hour_o'][13,0,0]=99
    assert example(d,'B',ev)['reasons'][14,0]==1
    d['hour_o'][12,8,0]=d['hour_c'][12,8,0]=101
    assert not example(d,'B',ev)['reasons'].any()
