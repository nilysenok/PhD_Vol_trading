import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(245,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(245,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0]),(16,[0,1])]


def lead():
    d=uniform()
    d['hh'][:15,2]=.99
    d['hh'][15:,0]=.99
    d['c'][:15,2]=120
    d['c'][15:,0]=130
    return d


def test_last():
    d=lead()
    d['c'][11:16,1]=[100,103,105,106,105]
    d['c'][14,2]=140
    assert not example(d,'A',EVENTS)['team'][16,1]
    d['fresh'][14,1]=False
    assert example(d,'A',EVENTS)['team'][16,1]


def test_break():
    d=lead()
    d['hour_k'][16,:,1]=False
    d['hh'][16:,3]=1
    d['c'][16:,2]=200
    d['hour_k'][16,2,3]=False
    assert example(d,'B',EVENTS)['team'][17,3]
    d['hour_k'][16,:,3]=True
    assert not example(d,'B',EVENTS)['team'][17,3]
    assert example(d,'I',EVENTS)['team'][17,3]
    d['hour_k'][16,:,1]=True
    assert example(d,'B',EVENTS)['team'][17,1]


def test_switch():
    d=lead()
    d['hour_k'][16:19,:,1]=False
    d['hh'][16:,0]=.79
    assert not example(d,'C',EVENTS)['team'][17,1]
    assert example(d,'J',EVENTS)['team'][17,1]
    d['fresh'][16,1]=False
    d['hh'][17,1]=1.
    assert not example(d,'J',EVENTS)['team'][18,1]
