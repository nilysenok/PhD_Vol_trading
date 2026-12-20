import numpy as np
import flow4
from gate4 import check,market,compare,data


def test_future():
    check(229,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(229,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[1,2,3])]


def test_break():
    d=uniform()
    d['c'][13:17,0] = [101,100,98,98]
    d['hour_k'][18,:3,3] = False
    a = example(d,'A',EVENTS)
    assert a['team'][15,0] and not a['team'][16,0]
    assert example(d,'G',EVENTS)['team'][14,3]
    assert not a['team'][17,0] and a['reasons'][17,0]==4


def test_pending():
    d=uniform()
    d['hour_k'][13,:2,3] = False
    d['hour_k'][15:,:,0] = False
    d['c'][18,0] = 101
    for lag in ((1,1),(2,2)):
        b = example(d,'B',EVENTS,lag)
        assert b['reasons'][14,3]==6 and b['team'][14,0]
        assert b['reasons'][16,3]==4 and not b['team'][18,3]
        assert b['team'][19,3] and b['reasons'][19,3]==5
        assert example(d,'E',EVENTS,lag)['team'][16,3]


def test_progress():
    d=uniform()
    d['hour_k'][15:,:,0] = False
    d['hour_k'][15:,:,1] = False
    d['hour_k'][17:,:,1] = True
    d['c'][20,1] = 103
    c = example(d,'C',EVENTS[:1])
    assert c['team'][16].sum()==1 and c['team'][18].sum()==2
    assert c['team'][20].sum()==2 and c['team'][21].sum()==3
    assert example(d,'F',EVENTS[:1])['team'][19].sum()==3
    assert example(d,'J',EVENTS[:1])['team'][16].sum()==2


def test_order_and_expiry():
    d=uniform()
    events = [(12,[0,1,2]),(14,[2,3,4])]
    d['hour_k'][13,:3,3] = d['hour_k'][13,:1,4] = False
    d['hour_k'][14:,:,3] = False
    d['hour_k'][15:,:,0] = False
    d['c'][17,0] = 102
    b = example(d,'B',events)
    assert b['reasons'][14,4]==6 and b['reasons'][14,3]==6
    assert b['reasons'][16,3]!=4
    assert b['reasons'][18,4]==5
