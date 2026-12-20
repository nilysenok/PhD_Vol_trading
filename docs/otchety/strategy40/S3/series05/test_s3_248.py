import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(248,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(248,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[0,1,2])]


def test_owned():
    d=uniform()
    d['hour_k'][14,:,0]=False
    assert not example(d,'A',EVENTS)['team'][15,0]
    assert example(d,'E',EVENTS)['team'][15,0]
    d['hour_k'][14,1:,0]=True
    a=example(d,'A',EVENTS)
    assert a['fills'][128,0]<0 and a['team'][15,0]
    d['hour_k'][:15,:,0]=False
    assert not example(d,'G',EVENTS)['team'][15,0]
    assert example(d,'A',EVENTS)['team'][15,0]


def test_new_buyer():
    d=uniform()
    d['hour_k'][14,:,0]=False
    d['hour_k'][:17,:,3]=False
    d['hh'][15:,3]=.99
    b=example(d,'B',EVENTS)
    assert b['team'][15].sum()==2 and b['team'][16,3]
    assert b['team'][17,2] and not b['team'][18,2]
    assert not example(d,'F',EVENTS)['team'][17,2]
    assert not example(d,'I',EVENTS)['team'][16,2]


def test_challenger():
    d=uniform()
    d['hh'][14:,0]=.78
    assert not example(d,'C',EVENTS)['reasons'][15,1]
    assert example(d,'J',EVENTS)['reasons'][15,1]==4
    d['hh'][14:,1]=.91
    assert example(d,'C',EVENTS)['reasons'][15,1]==4
