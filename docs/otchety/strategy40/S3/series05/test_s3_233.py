import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(233,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(233,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def test_jump():
    d=uniform()
    d['hh'][14:,3]=.99
    assert not example(d,'A',EVENTS)['team'][15,3]
    d['hour_k'][14,1,3]=False
    a=example(d,'A',EVENTS)
    assert a['team'][15,3] and a['fills'][9*15+2,3]==1
    d['fresh'][13,3]=False
    assert not example(d,'A',EVENTS)['team'][15,3]
    assert example(d,'G',EVENTS)['team'][15,3]


def test_layers():
    d=uniform()
    d['hh'][14:,3]=.88
    d['hh'][16:,3]=.99
    d['hh'][16:,4]=.98
    b=example(d,'B',EVENTS)
    assert not b['team'][15,3]
    assert b['team'][17,3] and not b['team'][17,4]
    assert example(d,'I',EVENTS)['team'][17,4]
    assert b['reasons'][18,3]==0
    d['hh'][15,3]=.62
    assert not example(d,'B',EVENTS)['team'][17,3]


def test_meet():
    d=uniform()
    d['hh'][14:,3]=.98
    d['hh'][15:,4]=.99
    c=example(d,'C',EVENTS)
    assert c['team'][16,[3,4]].all() and c['reasons'][17].sum()==0
    d['hh'][14,4]=.99
    assert not example(d,'C',EVENTS)['team'][15,3]
    assert example(d,'J',EVENTS)['team'][15,3]
    d['passed'][14,3]=False
    assert example(d,'J',EVENTS+[(16,[0,1,2])])['reasons'][17].sum()==0
