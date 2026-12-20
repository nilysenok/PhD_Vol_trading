import numpy as np
from livecheck3 import check,market,compare,data


def test_future():
    check(182,market(),cuts=(12,28,63))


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
    return compare(182,d,data(d),(r,m),k,lag)


def test_serial():
    d = uniform()
    turns = [(12,[0]),(16,[1,2])]
    sim = example(d,'A',turns)
    assert sim['team'][16,1] and not sim['team'][17,2]
    d['c'][16,2] = 130
    assert example(d,'A',turns)['team'][17,2]
    assert not example(d,'C',turns)['team'][17,2]
    d['hour_k'][16,2:,0]=False
    assert example(d,'C',turns)['team'][17,2]


def test_break():
    d = uniform()
    turns = [(12,[0,1,2]),(16,[2,3,4])]
    d['hour_o'][15,2,:5] = [130,105,95,90,105]
    sim = example(d,'B',turns)
    assert sim['team'][16,4] and sim['reasons'][16,1]==3
    d['hour_o'][15,2,4] = np.nan
    assert example(d,'B',turns)['team'][16,3]
