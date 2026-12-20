import numpy as np
from livecheck3 import check,market,compare,data


def test_future():
    check(187,market(),cuts=(12,28,63))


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
    return compare(187,d,data(d),(r,m),k,lag)


def test_confirm():
    d=uniform()
    events = [(12,[0]),(16,[1])]
    d['hour_o'][15,0,1] = 110
    d['hour_o'][16,0,1] = 90
    assert example(d,'A',events)['team'][17,1]
    d['hour_k'][16,2,1] = False
    assert not example(d,'A',events)['team'][17,1]


def test_banned():
    d=uniform()
    events = [(12,[0]),(16,[1]),(17,[0])]
    d['hour_o'][15:17,0,1]=110
    assert example(d,'B',events)['reasons'][17,0]==3
    d['hour_o'][16,0,1]=90
    assert example(d,'B',events)['team'][17,0]


def test_new_source():
    d=uniform()
    d['hour_o'][15,0,2:4]=110
    d['k'][16,2:4]=False
    d['hour_o'][17,0,2:4]=90
    events=[(12,[0]),(16,[0,1,2])]
    sim=example(d,'C',events)
    assert sim['team'][17].sum()==2 and sim['reasons'][18,2]==5
    d['k'][16,2]=True
    assert example(d,'C',events)['team'][18].sum()==2
