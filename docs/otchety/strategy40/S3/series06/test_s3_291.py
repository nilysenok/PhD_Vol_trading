import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(291,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(291,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def vacant():
    d=uniform()
    d['hour_k'][:,:,1:3]=False
    d['k'][:,1:3]=False
    return d


def test_double():
    d=vacant()
    d['hh'][13,0]=.6
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    d['fresh'][12,2]=False
    assert not example(d,'A',ev)['reasons'].any()


def test_max():
    d=vacant()
    d['c'][14,:2]=[99,101]
    d['c'][16,0]=102
    assert list(example(d,'B',ev)['reasons'][15:18,0])==[1,2,3]
    d['c'][13,1]=101
    assert not example(d,'B',ev)['reasons'].any()


def test_on():
    d=vacant()
    d['hour_k'][13,8,1]=True
    d['hour_k'][14:,:,1]=True
    d['k'][13:,1]=True
    d['c'][14,:2]=101
    assert list(example(d,'C',ev)['reasons'][14:16,0])==[1,3]
    d['hour_k'][13,0,1]=True
    assert not example(d,'C',ev)['reasons'].any()
