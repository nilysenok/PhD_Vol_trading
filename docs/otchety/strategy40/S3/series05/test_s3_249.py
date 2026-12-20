import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(249,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(249,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0])]


def race():
    d=uniform()
    d['hour_k'][:15,:,3:5]=False
    d['hour_k'][15,:5,3]=False
    d['hh'][14:,3:5]=[.99,.98]
    return d


def test_prefer():
    d=race()
    a=example(d,'A',EVENTS)
    assert a['reasons'][16,4]==4 and not a['orders'][:9*16,4].any()
    assert example(d,'G',EVENTS)['team'][16,3]
    d['hour_k'][15,7,4]=False
    assert example(d,'A',EVENTS)['team'][16,3]
    assert not example(d,'A',EVENTS+[(15,[0])])['team'][16,3]


def test_outside():
    d=race()
    d['hh'][14:16,3:5]=.5
    assert example(d,'B',EVENTS)['team'][17,4]
    assert example(d,'I',EVENTS)['team'][17,3]
    d['hour_k'][16,3,4]=False
    assert example(d,'B',EVENTS)['team'][17,3]


def test_sold():
    d=race()
    d['hh'][14,3:5]=.50
    assert not example(d,'C',EVENTS)['team'][16,4]
    assert example(d,'F',EVENTS)['team'][16,4]
    d['hour_k'][15,:,0]=False
    assert example(d,'C',EVENTS)['team'][16,4]
    assert example(d,'J',EVENTS)['team'][16,3]
