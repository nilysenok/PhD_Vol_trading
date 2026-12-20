import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(292,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(292,d,data(d),(r,m),k,lag)


ev=[(12,[0,1])]


def test_all():
    d=uniform()
    d['hh'][13,2]=.96
    a=example(d,'A',ev)
    assert list(a['reasons'][14:16,1])==[1,3] and not a['reasons'][:,0].any()
    d['fresh'][12,0]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_last():
    d=uniform()
    d['c'][12:15,2]=[98,101,99]
    d['c'][13,1]=99
    a=example(d,'B',ev)
    assert list(a['reasons'][14:16,1])==[1,3] and not a['reasons'][:,0].any()
    d['c'][12,2]=100
    assert not example(d,'B',ev)['reasons'][14,1]


def test_sole():
    d=uniform()
    d['passed'][12,2:4]=False
    d['hh'][13,2]=.98
    assert list(example(d,'C',ev)['reasons'][14:16,0])==[1,3]
    d['hh'][13,3]=.91
    assert not example(d,'C',ev)['reasons'].any()
