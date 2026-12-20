import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(304,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(304,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_order():
    d=uniform()
    d['c'][12,0]=99
    d['hour_k'][13,5:,1]=False
    a=example(d,'A',ev,(1,2))
    assert a['reasons'][14,0]==3
    d['hour_k'][13,5,1]=True
    assert example(d,'A',ev,(1,2))['reasons'][14,0]==2
    d['hour_k'][12,8,1]=False
    b=example(d,'A',ev)
    assert b['reasons'][14,0]==3
    assert list(np.flatnonzero(b['fills'][13*9:14*9,1]<0))==[0,8]
    d['hour_k'][13,:,1]=False
    assert example(d,'A',ev)['reasons'][14,0]==2


def test_cycle():
    d=uniform()
    d['c'][12,:2]=[97,98]
    d['hour_k'][13,2:,2]=False
    assert list(example(d,'B',ev)['reasons'][13:16,0])==[1,2,3]
    d['c'][12,2]=99
    assert not example(d,'B',ev)['reasons'].any()


def test_single():
    d=uniform()
    d['c'][12,0]=98
    assert list(example(d,'C',[(12,[0]),(14,[0,1])])['reasons'][13:16,0])==[1,2,3]
