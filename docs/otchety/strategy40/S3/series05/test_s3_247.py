import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(247,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(247,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def swap():
    d=uniform()
    d['hour_k'][:16,:,2]=False
    d['hh'][14:,3]=.99
    return d


def test_reclaim():
    d=swap()
    a=example(d,'A',EVENTS)
    assert a['team'][15,3] and a['team'][17,2]
    assert a['fills'][9*17,3]==-1
    assert example(d,'E',EVENTS)['team'][17,3]
    d['hour_k'][:,:,2]=True
    assert not example(d,'A',EVENTS)['team'][15,3]


def test_wins():
    d=swap()
    d['c'][15,[2,3]]=110
    d['hour_o'][15,:,2:4]=d['hour_c'][15,:,2:4]=110
    d['hour_o'][15,0,3]=99
    assert example(d,'B',EVENTS)['team'][16,2]
    assert example(d,'I',EVENTS)['team'][16,3]
    d['hour_o'][15,0,3]=d['hour_c'][15,0,3]=np.nan
    assert example(d,'B',EVENTS)['team'][16,3]


def test_other():
    d=swap()
    assert example(d,'C',EVENTS)['team'][15,4]
    d['passed'][13,2]=False
    assert not example(d,'C',EVENTS)['team'][15,4]
    assert example(d,'J',EVENTS)['team'][15,4]
