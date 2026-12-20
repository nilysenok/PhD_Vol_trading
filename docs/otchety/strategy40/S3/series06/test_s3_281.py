import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(281,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(281,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_two_peaks():
    d=uniform()
    d['c'][12:19,0]=[100,103,99,102,98,103,104]
    a=example(d,'A',ev)
    assert not a['reasons'][:17,0].any()
    assert list(a['reasons'][17:20,0])==[1,2,3]
    d['fresh'][13,0]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_five():
    d=uniform()
    d['c'][12:18,0]=[101,99,98,100,97,102]
    assert list(example(d,'B',ev)['reasons'][17:19,0])==[1,3]
    d['c'][16,0]=98
    assert not example(d,'B',ev)['reasons'].any()


def test_bounce():
    d=uniform()
    d['hour_c'][12:18,8,0]=[99,98,100,101,100,102]
    d['hour_o'][13:18,0,0]=[97,96,98,102,99]
    a=example(d,'C',ev)
    assert a['reasons'][14,0]==1 and a['reasons'][18,0]==3
    d['hour_c'][12,8,0]=100
    assert not example(d,'C',ev)['reasons'].any()
