import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(252,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(252,d,data(d),(r,m),k,lag)


def missing(d,i,j):
    d['hour_c'][i,4,j] = d['hour_o'][i,4,j] = np.nan


def test_new():
    d = uniform()
    missing(d,12,0)
    ev = [(12,[3,4,5])]
    for k,i,j in [('A',15,0),('G',14,0),('D',13,0),('C',13,1),('J',13,1)]:
        a = example(d,k,ev)
        assert np.flatnonzero(a['team'][:,j])[0]==i
    assert example(d,'C',ev)['reasons'][13,1]==4


def test_owner():
    d = uniform()
    missing(d,12,5)
    d['hh'][11,5] = .94
    d['hh'][12,0] = .91
    d['hh'][11,0] = .99
    ev = [(12,[3,4,5])]
    assert set(np.flatnonzero(example(d,'C',ev)['team'][13]))=={0,3,5}
    assert not example(d,'J',ev)['team'][13,0]
    assert not example(d,'B',ev)['team'][13,0]
    assert example(d,'D',ev)['team'][13,0]
    d['hh'][12,0] = .96
    d['hh'][11,5] = .96
    d['hh'][11,0] = .98
    assert not example(d,'B',ev)['team'][13,0]


def test_fresh():
    d = uniform()
    d['fresh'][12,5] = False
    ev = [(12,[3,4,5]),(16,[5])]
    for k in 'ABCDEFGIJ':
        a = example(d,k,ev)
        assert not a['team'][13:15,0].any()
        assert a['team'][15,0] and not a['team'][16:,0].any()
