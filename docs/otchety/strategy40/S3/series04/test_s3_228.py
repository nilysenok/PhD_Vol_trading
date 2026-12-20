import numpy as np
import flow4
from gate4 import check,market,compare,data


def test_future():
    check(228,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(228,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[1,2,3]),(18,[0,1,3])]


def test_maximum():
    d=uniform()
    d['c'][13:20,0] = [102,103,101,100,98,97,104]
    d['c'][19,3] = 96
    a = example(d,'A',EVENTS)
    assert a['team'][15,0] and not a['team'][16:20,0].any()
    assert a['team'][20,0]
    assert not example(d,'G',EVENTS)['team'][14,0]


def test_asynchronous():
    d=uniform()
    d['hour_k'][14,:2,1:3] = False
    d['hour_k'][15,:3,2] = False
    d['hour_k'][19,:3,0] = False
    b = example(d,'B',EVENTS)
    assert b['team'][15,0] and not b['team'][16:20,0].any()
    assert b['reasons'][20,0]==5 and not b['team'][20,0]
    assert b['team'][20,2] and b['team'][20].sum()==3
    d['hour_k'][17:,:,2] = False
    assert example(d,'B',EVENTS)['team'][20,0]


def test_skipped():
    d=uniform()
    d['hour_k'][15:17,:,0] = False
    d['hour_k'][20:,:,3] = False
    for lag in ((1,1),(2,2)):
        c = example(d,'C',EVENTS,lag)
        assert not c['team'][14,3] and c['team'][14,0]
        assert c['held'][17*9,3]
        assert not c['team'][18:21,0].any() and c['team'][21,0]
        assert c['reasons'][21,0]==5


def test_release_on_departure():
    d=uniform()
    d['hour_k'][15:17,:,0] = False
    d['hour_k'][14:,:,3] = False
    a = example(d,'C',EVENTS+[(20,[1,2,3]),(22,[0])])
    assert not a['team'][18:20,0].any() and a['team'][22,0]
