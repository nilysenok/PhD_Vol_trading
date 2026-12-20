import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(255,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(255,d,data(d),(r,m),k,lag)


ev = [(12,[0]),(14,[0,1])]


def fall():
    d=uniform()
    d['hour_k'][:,:,1]=d['k'][:,1]=False
    d['hh'][14:,1]=.87
    d['hh'][14,2:4]=[.95,.93]
    d['hh'][15:,1]=.95
    return d


def test_outpace():
    d=fall()
    for k in 'AGFCJE':
        assert example(d,k,ev)['team'][15,1]
    for k in 'FC':
        assert not example(d,k,ev)['team'][16,1]
    assert example(d,'J',ev)['team'][16,1]
    assert not example(d,'D',ev)['team'][15,1]
    d['hh'][14,1]=.85
    assert not example(d,'A',ev)['team'][15,1]


def test_level():
    d=fall()
    d['c'][14,1]=90
    assert example(d,'B',ev)['team'][15,1]
    assert not example(d,'I',ev)['team'][15,1]
    d['fresh'][14,1]=False
    assert example(d,'B',ev)['reasons'][15,1]==5


def test_buy_first():
    d=fall()
    d['hour_k'][:,:,1]=d['k'][:,1]=True
    a=example(d,'D',ev,(2,2))
    assert a['team'][15,1] and a['reasons'][15,1]==2


def test_prior_drop():
    d=fall()
    d['hh'][14,2:4]=.7
    d['hh'][14,1]=.84
    d['hh'][15,1:4]=[.86,.97,.98]
    assert example(d,'G',ev)['team'][16,1]
    assert not example(d,'A',ev)['team'][16,1]
