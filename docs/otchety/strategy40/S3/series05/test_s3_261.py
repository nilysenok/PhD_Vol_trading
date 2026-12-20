import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(261,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(261,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def cross():
    d=uniform()
    d['hh'][15:,3]=.99
    return d


def test_cost():
    d=cross()
    d['c'][15,3]=101
    d['hour_o'][12,3,3]=102
    assert example(d,'A',ev)['team'][16,3]
    assert not example(d,'A',ev,(2,1))['team'][16,3]
    d['c'][15,2]=103
    assert example(d,'F',ev)['team'][16,3]
    assert not example(d,'A',ev)['team'][16,3]


def test_coactive():
    d=cross()
    d['c'][15,3]=101
    d['hour_k'][14,1,3]=False
    d['hour_c'][14,2,3]=102
    assert example(d,'C',ev)['team'][16,3]
    assert not example(d,'J',ev)['team'][16,3]


def test_age():
    d=cross()
    e=[(12,[0,1,3]),(14,[0,1,2])]
    assert example(d,'B',e)['reasons'][16,3]==5
    assert example(d,'I',e)['reasons'][16,3]==4
    assert example(d,'B',ev)['reasons'][16,3]==4


def test_absent():
    d=cross()
    d['hour_o'][12,2,3]=d['hour_c'][12,2,3]=np.nan
    assert example(d,'A',ev)['reasons'][16,3]==6
    assert example(d,'C',ev)['reasons'][16,3]==1
