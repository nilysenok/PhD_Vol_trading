import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(268,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(268,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_peak():
    d=uniform()
    d['hh'][13,3]=1
    assert example(d,'A',ev)['reasons'][15,3]==3
    assert example(d,'D',ev)['team'][15,3]
    assert example(d,'A',ev+[(15,[3])])['reasons'][15,3]==4


def test_gate():
    d=uniform()
    d['hh'][12:,3]=.99
    d['passed'][12,3]=False
    d['c'][15,3]=102
    r=example(d,'B',ev)
    assert r['team'][15,3] and r['reasons'][17,3]==3
    assert example(d,'E',ev)['team'][17,3]


def double():
    d=uniform()
    d['hour_k'][12:14,:,2]=False
    d['hour_k'][13,8,2]=True
    d['k'][12,2]=False
    d['c'][12:14,3]=[99,101]
    d['hh'][13,3]=.99
    return d


def test_both():
    d=double()
    a=example(d,'C',ev)
    assert a['reasons'][14,3]==1
    assert a['team'][15,3] and a['reasons'][16,3]==3
    d['fresh'][15,2]=False
    assert example(d,'C',ev)['reasons'][18,3]==3


def test_paid():
    d=double()
    d['hour_k'][:,:,2]=d['k'][:,2]=True
    assert not example(d,'C',ev)['team'][14,3]
