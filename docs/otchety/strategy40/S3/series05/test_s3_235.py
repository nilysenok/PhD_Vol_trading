import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(235,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(235,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def runin():
    d=uniform()
    d['hour_k'][:14,:,3]=False
    d['k'][:14,3]=False
    d['hh'][15:,3]=.99
    return d


def test_peak():
    d=runin()
    assert not example(d,'A',EVENTS)['team'][16,3]
    assert example(d,'G',EVENTS)['team'][16,3]
    d['hour_c'][15,7,3]=101
    d['hour_c'][15,8,3]=d['hour_o'][15,8,3]=np.nan
    assert example(d,'A',EVENTS)['team'][16,3]
    d['hour_k'][15,2,3]=False
    assert not example(d,'A',EVENTS)['team'][16,3]
    assert example(d,'E',EVENTS)['team'][16,3]


def test_cross():
    d=runin()
    d['hour_c'][14,1:,3]=101
    d['hour_c'][15,:3,3]=[99,100,102]
    assert example(d,'B',EVENTS)['team'][16,3]
    assert not example(d,'I',EVENTS)['team'][16,3]
    d['hour_c'][14,5,3]=98
    assert not example(d,'B',EVENTS)['team'][16,3]


def test_then():
    d=runin()
    assert example(d,'C',EVENTS)['team'][16,3]
    other=[(12,[4,5,6]),(15,[0,1,2])]
    assert not example(d,'C',other)['team'][16,3]
    assert example(d,'J',other)['team'][16,3]
    d['hour_k'][:14,:,3]=True
    assert not example(d,'C',EVENTS)['team'][16,3]
