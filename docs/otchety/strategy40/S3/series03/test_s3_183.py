import numpy as np
from livecheck3 import check,market,compare,data


def test_future():
    check(183,market(),cuts=(12,28,63))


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
    return compare(183,d,data(d),(r,m),k,lag)


def test_new():
    d=uniform()
    events = [(12,[]),(16,[])]
    d['c'][15,3:6] = 130
    d['hh'][15:,3] = 1
    d['c'][16,:3] = 115
    a = example(d,'A',events)
    assert a['team'][16,3] and a['team'][17,0]
    b = example(d,'B',events)
    assert b['team'][16,0] and b['team'][17,3]
    assert example(d,'D',events)['reasons'][16].sum()==3
    d['passed'][15,4]=False
    assert not example(d,'D',events)['reasons'].any()


def test_hold():
    d=uniform()
    d['c'][15,3:6]=130
    d['hh'][15,3]=1
    d['hour_k'][13,:3,0]=False
    d['hour_o'][13,:,0]=105
    events=[(12,[]),(16,[]),(17,[])]
    c=example(d,'C',events)
    assert c['reasons'][16,0]==4 and not c['reasons'][16,1]
    e=example(d,'E',events)
    assert e['team'][16,[1,2,3]].all() and e['team'][17,[0,4,5]].all()
