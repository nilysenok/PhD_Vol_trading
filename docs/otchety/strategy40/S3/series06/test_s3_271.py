import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(271,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(271,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_all():
    d=uniform()
    d['hour_c'][12,2:,0]=99
    d['hour_c'][13,:,0]=101
    d['hour_c'][14,:,0]=102
    r=example(d,'A',ev)
    assert list(r['reasons'][13:15,0])==[1,3]
    b=example(d,'A',ev,(1,2))
    assert list(b['reasons'][13:16,0])==[1,2,3]
    d['hour_c'][12,3,0]=100
    assert not example(d,'A',ev)['reasons'].any()


def test_pair():
    d=uniform()
    d['hour_c'][12,2:4,0]=[99,98]
    d['hour_c'][13,2:5,0]=[101,100,102]
    d['hour_c'][14,1:3,0]=[101,102]
    a=example(d,'B',ev)
    assert list(a['reasons'][13:16,0])==[1,2,3]
    d['hour_c'][12,3,0]=99
    assert not example(d,'B',ev)['reasons'].any()


def test_first():
    d=uniform()
    d['hour_c'][12,2,0]=101
    d['hour_c'][12,-1,0]=99
    d['hour_c'][13,0,0]=102
    d['hour_c'][13,-1,0]=103
    assert list(example(d,'C',ev)['reasons'][13:15,0])==[1,3]
    assert not example(d,'C',ev,(2,1))['reasons'].any()
