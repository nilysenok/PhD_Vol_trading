import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(273,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(273,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_from_flat():
    d=uniform()
    d['hour_c'][13,3:5,0]=[99,103]
    d['c'][13:15,0]=[103,102]
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    d['hour_c'][12,3,0]=101
    assert not example(d,'A',ev)['reasons'].any()


def test_days():
    d=uniform()
    d['c'][12:16,0]=[99,103,100,101]
    assert list(example(d,'B',ev)['reasons'][15:17,0])==[1,3]
    d['fresh'][13,0]=False
    assert not example(d,'B',ev)['reasons'][:17].any()
    assert example(d,'B',ev)['reasons'][17,0]==1


def test_both_ways():
    d=uniform()
    d['hour_c'][12,2:7,0]=[99,100,101,100,99]
    d['hour_c'][13:15,:,0]=102
    assert list(example(d,'C',ev)['reasons'][13:15,0])==[1,3]
    assert list(example(d,'C',ev,(1,2))['reasons'][13:16,0])==[1,2,3]
    d['hour_c'][12,6,0]=101
    assert not example(d,'C',ev)['reasons'].any()
