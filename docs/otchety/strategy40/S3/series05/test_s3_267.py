import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(267,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(267,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def traded():
    d=uniform()
    d['hh'][13:,3]=.99
    d['hh'][14:,4]=.98
    d['hour_k'][15:,:,3]=d['k'][15:,3]=False
    d['hour_o'][15,:,3]=101
    d['c'][15:,4]=102
    return d


def test_second():
    d=traded()
    assert example(d,'B',ev)['reasons'][16,4]==7
    assert example(d,'I',ev)['reasons'][15,4]==7
    assert example(d,'C',ev)['reasons'][16,4]==7
    d['hour_o'][15,:,3]=100
    assert example(d,'C',ev)['reasons'][16,3]==8
    assert example(d,'J',ev)['reasons'][16,4]==7


def test_missing_growth():
    d=traded()
    d['fresh'][13,4]=False
    assert example(d,'C',ev)['reasons'][16,4]==9


def test_return():
    d=traded()
    assert example(d,'A',ev)['reasons'][16,2]==5
    d['c'][14,3]=110
    assert example(d,'A',ev)['reasons'][15,3]==6
    assert example(d,'G',ev)['reasons'][16,2]==5


def test_first_only():
    d=traded()
    d['hour_k'][14,4:,3]=False
    d['k'][14,3]=False
    assert example(d,'B',ev)['reasons'][15,4]==7
    assert not example(d,'D',ev)['team'][16,4]
