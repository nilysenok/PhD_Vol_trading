import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(236,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(236,d,data(d),(r,m),k,lag)


def two():
    d=uniform()
    d['month'][:]=0
    d['month'][16:]=1
    d['hh'][15:,3:6]=[.99,.98,.97]
    return d


def test_transfer():
    d=two()
    e=[(12,[0,1,2]),(14,[3,4,5])]
    a=example(d,'A',e)
    assert a['team'][14,0] and not a['team'][14,3]
    assert a['team'][16,[3,4,5]].all()
    assert not example(d,'E',e)['team'][14].any()
    assert example(d,'D',e)['team'][16,3]
    assert example(d,'F',e)['team'][14,3]
    assert not example(d,'G',e)['team'][14,3]


def test_confirm():
    d=two()
    e=[(12,[0,1,2]),(14,[3]),(15,[3]),(17,[0])]
    b=example(d,'B',e)
    assert b['team'][14,3] and not b['team'][15,3]
    assert b['team'][16,3] and not b['team'][17,3]
    assert example(d,'I',e)['team'][17,3]


def test_lane():
    d=two()
    e=[(12,[0,1,2]),(14,[2,3,4]),(15,[3,4,5])]
    c=example(d,'C',e)
    assert c['team'][14,[0,2,3]].all()
    assert c['team'][15,[0,3,4]].all()
    assert example(d,'J',e)['team'][15,[0,3,4]].all()
    assert c['team'][16,[3,4,5]].all()
