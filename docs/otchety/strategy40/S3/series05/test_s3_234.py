import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(234,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(234,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[0,1])]


def wait():
    d=uniform()
    d['hh'][13:,3]=.84
    d['passed'][13:16,[2,3]]=False
    return d


def test_pending():
    d=wait()
    a=example(d,'A',EVENTS)
    b=example(d,'B',EVENTS)
    assert a['team'][14,2] and not b['team'][14,2]
    assert not a['team'][17,2] and b['team'][17,3]
    assert example(d,'G',EVENTS)['team'][17,2]
    assert example(d,'D',EVENTS)['team'][14,4]
    assert example(d,'C',EVENTS)['team'][17,3]
    assert example(d,'F',EVENTS)['team'][17,2]


def test_other_first():
    d=wait()
    d['passed'][15,2]=True
    assert example(d,'C',EVENTS)['team'][16,2]
    d['fresh'][14,2]=False
    assert not example(d,'C',EVENTS)['team'][16,2]
    assert example(d,'J',EVENTS)['team'][16,2]
    assert not example(d,'C',EVENTS+[(15,[0,1])])['team'][16,2]


def test_loss():
    d=wait()
    d['hh'][14:,4]=.99
    assert not example(d,'A',EVENTS)['team'][15,2]
    assert not example(d,'B',EVENTS)['team'][17,3]
    assert example(d,'I',EVENTS)['team'][17,3]
    assert not example(d,'E',EVENTS)['team'][15,4]
    d['hh'][14:,1]=.19
    assert example(d,'E',EVENTS)['team'][15,4]
