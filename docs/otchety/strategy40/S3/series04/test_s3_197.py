import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(197,market(),cuts=(12,28,63))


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
    return compare(197,d,data(d),(r,m),k,lag)


def test_tied():
    d=uniform()
    events=[(12,[0,1]),(16,[2,3])]
    for k,j in zip('ABCDEF',([0],[],[],[0,1],[0],[])):
        sim=example(d,k,events)
        assert np.flatnonzero(sim['team'][16,:2]).tolist()==j


def test_order():
    d=uniform()
    events=[(12,[0,1,2]),(16,[3,4,5])]
    d['hour_k'][12,:2,0]=False
    d['hour_k'][12,:4,2]=False
    for k,j in [('A',1),('B',2),('E',0)]:
        sim=example(d,k,events)
        assert np.flatnonzero(sim['team'][16,:3]).tolist()==[j]


def test_continuous_right():
    d=uniform()
    d['hour_k'][13,:5,0]=False
    events=[(12,[0,1]),(14,[0,1]),(16,[2,3])]
    for k,j in [('C',1),('F',0)]:
        sim=example(d,k,events)
        assert np.flatnonzero(sim['team'][16,:2]).tolist()==[j]
    d['hour_k'][13,:5,1]=False
    assert not example(d,'C',events)['team'][16,:2].any()
