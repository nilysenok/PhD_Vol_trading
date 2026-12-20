import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(251,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(251,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def group():
    d=uniform()
    d['hour_k'][:14,:,3:6]=False
    d['hour_c'][13,:,3]=d['hour_c'][13,:,4]=np.arange(101,110)
    return d


def test_overlap():
    d=group()
    assert example(d,'A',EVENTS)['team'][15,[3,5]].all()
    assert example(d,'G',EVENTS)['team'][15,[3,4]].all()
    d['hour_o'][13,3,5]=d['hour_c'][13,3,5]=np.nan
    assert example(d,'A',EVENTS)['team'][15,[3,4]].all()
    d['hour_k'][15,3,3]=False
    assert not example(d,'F',EVENTS)['team'][16,3]


def test_distinct():
    d=group()
    d['hour_k'][15,3,6]=False
    d['hour_k'][16,1,7]=False
    d['hour_c'][16,1,7]=101.
    assert example(d,'I',EVENTS)['team'][16,6]
    b=example(d,'B',EVENTS)
    assert not b['team'][16,6] and b['team'][17,[3,7]].all()
    assert not example(d,'B',EVENTS+[(17,[0,1,2])])['team'][17,7]


def test_rebound():
    d=group()
    d['hour_c'][14,[1,5],3]=99
    d['hour_c'][14,[2,5],4]=99
    assert not example(d,'C',EVENTS)['team'][15,4]
    assert example(d,'J',EVENTS)['team'][15,4]
    d['hour_c'][14,6,4]=98
    assert example(d,'C',EVENTS)['team'][15,4]
