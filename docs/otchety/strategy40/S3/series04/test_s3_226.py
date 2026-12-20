import numpy as np
import flow4
from gate4 import check,market,compare,data


def test_future():
    check(226,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(226,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[1,2,3]),(18,[0,1,2])]


def test_fresh_break():
    d = uniform()
    d['c'][13,0] = 108
    d['hour_k'][15:20,:,0] = False
    for lag in ((1,1),(2,2)):
        a = example(d,'A',EVENTS,lag)
        assert a['team'][14,0] and not a['team'][18:21,0].any()
        assert a['team'][21,0]
        assert example(d,'D',EVENTS,lag)['team'][18,0]
        assert not example(d,'G',EVENTS,lag)['team'][14,0]


def test_newcomer():
    d = uniform()
    d['hour_k'][14,:,3] = False
    d['hour_k'][20:,:,3] = False
    b = example(d,'B',EVENTS)
    assert b['team'][15,0] and not b['team'][16:21,0].any()
    assert b['team'][21,0]
    control = example(d,'E',EVENTS)
    assert control['reasons'][18,0]==0 and not control['team'][18,0]
    assert control['team'][18,3] and control['team'][18].sum()==3
    d['hour_k'][17:,:,2] = False
    extra = EVENTS[:-1]+[(18,[0,1])]
    assert example(d,'E',extra)['team'][18,0]
    assert not example(d,'B',extra)['team'][18,0]
    assert not example(d,'I',EVENTS)['team'][14,0]


def test_diverge():
    d = uniform()
    d['c'][14,1:3] = 97
    d['hour_k'][19,:3,1] = False
    c = example(d,'C',EVENTS)
    assert c['team'][14,0] and not c['team'][15:20,0].any()
    assert c['team'][20,0]
    control = example(d,'F',EVENTS)
    assert control['reasons'][18,0]==0 and not control['team'][18,0]
    assert control['team'][18,3] and control['team'][18].sum()==3
    d['hour_k'][17:,:,2] = False
    extra = EVENTS[:-1]+[(18,[0,1])]
    assert example(d,'F',extra)['team'][18,0]
    assert not example(d,'C',extra)['team'][18,0]
    assert not example(d,'J',EVENTS)['team'][14,0]
