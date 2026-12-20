import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(246,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(246,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[0,3,4])]


def pair():
    d=uniform()
    d['hh'][13:,3:5]=[.99,.98]
    return d


def test_fee():
    d=pair()
    d['hour_k'][14,:,0]=False
    d['hour_o'][14,2,0]=100.05
    assert example(d,'G',EVENTS)['team'][15,4]
    assert not example(d,'A',EVENTS)['team'][15,4]
    d['hour_o'][14,2,0]=101
    assert example(d,'A',EVENTS)['team'][15,4]
    assert not example(d,'D',EVENTS)['team'][15,4]


def test_pairs():
    d=pair()
    d['hour_k'][12,:,2]=False
    d['hour_o'][14,:,2]=d['hour_c'][14,:,2]=np.nan
    assert not example(d,'B',EVENTS)['team'][15,3]
    assert example(d,'I',EVENTS)['team'][15,3]
    assert example(d,'F',EVENTS)['team'][15,3]
    assert example(d,'B',EVENTS)['team'][16,3]


def test_both():
    d=pair()
    d['hour_k'][:13,:,3:5]=False
    assert not example(d,'C',EVENTS)['team'][14,4]
    assert example(d,'J',EVENTS)['team'][14,4]
    d['hour_k'][13,0,4]=False
    assert example(d,'C',EVENTS)['team'][14,4]
    d['fresh'][12,4]=False
    assert not example(d,'C',EVENTS)['team'][14,4]
