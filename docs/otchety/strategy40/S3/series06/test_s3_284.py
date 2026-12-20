import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(284,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(284,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_both_rise():
    d=uniform()
    d['passed'][13:15,0]=False
    d['hh'][13:16,0]=[.91,.92,.93]
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    d['fresh'][12,0]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_sequence():
    d=uniform()
    d['hh'][13:15,0]=.5
    d['passed'][14:16,0]=False
    assert list(example(d,'B',ev)['reasons'][15:18,0])==[1,2,3]
    d['fresh'][15,0]=False
    assert example(d,'B',ev)['reasons'][17,0]==0
    d['fresh'][13,0]=False
    assert not example(d,'B',ev)['reasons'].any()


def test_first_rate():
    d=uniform()
    d['passed'][13:15,0]=False
    d['hh'][14:16,0]=.5
    assert list(example(d,'B',ev)['reasons'][15:18,0])==[1,2,3]
    d['hh'][13,0]=.5
    assert not example(d,'B',ev)['reasons'].any()


def test_discounts():
    d=uniform()
    d['passed'][13,0]=False
    d['c'][13:16,0]=[102,100,99]
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,3]
    d['c'][13,0]=100
    assert not example(d,'C',ev)['reasons'].any()
