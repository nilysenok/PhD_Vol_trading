import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(265,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(265,d,data(d),(r,m),k,lag)


ev = [(12,[0,1,2]),(16,[0,1,3])]


def early():
    d=uniform()
    d['hh'][13:,3]=.99
    return d


def test_peak():
    d=early()
    d['c'][17,3]=101
    a=example(d,'A',ev)
    assert a['reasons'][16,3]==3 and a['reasons'][18,3]==4
    assert not example(d,'G',ev)['team'][18,3]
    assert example(d,'C',ev)['team'][16,3]


def test_refusal():
    d=early()
    d['hh'][14,3]=.1
    assert not example(d,'B',ev)['team'][16,3]
    assert example(d,'I',ev)['team'][16,3]
    assert not example(d,'C',ev)['team'][16,3]
    d['c'][15,3]=101
    assert example(d,'B',ev)['team'][16,3]


def test_overlap():
    d=early()
    d['hh'][16:,4]=1
    d['c'][17,3]=110
    a=example(d,'A',ev)
    assert a['team'][17,4] and not a['team'][17,3]
    assert set(np.flatnonzero(a['team'][18]))=={0,3,4}
