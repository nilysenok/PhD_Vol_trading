import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(259,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(259,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def change():
    d=uniform()
    d['hh'][14,3]=.99
    d['k'][:,3]=d['hour_k'][:,:,3]=False
    return d


def test_restore():
    d=change()
    assert example(d,'A',ev)['reasons'][16,2]==3
    d['hour_k'][15,1,2]=False
    assert example(d,'A',ev)['reasons'][16,2]==4
    assert example(d,'G',ev)['reasons'][16,2]==3


def test_price():
    d=change()
    assert example(d,'B',ev)['reasons'][16,2]==4
    assert example(d,'I',ev)['reasons'][16,2]==3
    d['c'][15,2]=101
    assert example(d,'B',ev)['reasons'][16,2]==3


def test_round_trip():
    d=change()
    d['hour_k'][15,:4,3]=True
    a=example(d,'C',ev)
    assert a['reasons'][16,2]==3 and a['reasons'][16,3]==6
    assert not example(d,'A',ev)['team'][16,2]
    d['hour_k'][15,:,3]=d['k'][15,3]=True
    assert not example(d,'C',ev)['team'][16,2]
    assert example(d,'J',ev)['team'][16,2]


def test_meeting():
    d=change()
    a=example(d,'D',ev+[(16,[0,3])])
    assert not a['team'][16,2] and not a['reasons'][16].any()
