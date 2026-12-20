import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(237,market(),keys="ABCDEFGIJ",cuts=(12,28,63,131))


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
    return compare(237,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def test_wait_y():
    d=uniform()
    d['hh'][14:,3]=.99
    d['c'][16,1]=105
    a=example(d,'A',EVENTS)
    assert a['team'][15].sum()==2 and a['team'][17,3]
    assert example(d,'G',EVENTS)['team'][15].sum()==3
    assert example(d,'D',EVENTS)['team'][15,3]
    d['passed'][15,3]=False
    assert not example(d,'A',EVENTS)['team'][17,3]


def test_wait_k():
    d=uniform()
    d['hh'][14:,3]=.99
    d['hour_k'][14,4,3]=False
    d['c'][16,3]=101
    assert example(d,'B',EVENTS)['team'][17,3]
    assert example(d,'I',EVENTS)['team'][15].sum()==3
    assert example(d,'E',EVENTS)['team'][15,3]
    d['hour_k'][15,2,3]=False
    assert not example(d,'B',EVENTS)['team'][17,3]


def test_paid():
    d=uniform()
    d['hh'][128:,3]=1
    d['c'][128,3]=105
    r=example(d,'C',EVENTS)
    assert r['team'][130,3] and r['reasons'][130,3]==5
    d['hour_k'][129,:7,3]=False
    assert example(d,'C',EVENTS)['team'][130,3]==False
    assert example(d,'F',EVENTS)['team'][130,3]
    assert not example(d,'J',EVENTS)['team'][130,3]
    d['c'][129,3]=106
    assert example(d,'J',EVENTS)['team'][130,3]
    assert not example(d,'J',EVENTS+[(130,[0,1,2])])['team'][130,3]


def test_one_hour():
    d=uniform()
    d['hh'][128:,3]=1
    d['c'][128,3]=105
    d['hour_k'][129,:6,3]=False
    one=example(d,'C',EVENTS)
    two=example(d,'C',EVENTS,(2,1))
    assert one['fills'][9*129+8,3]==1
    assert one['team'][130,3] and not two['team'][130,3]
    assert not (two['fills'][9*129:,3]>0).any()
