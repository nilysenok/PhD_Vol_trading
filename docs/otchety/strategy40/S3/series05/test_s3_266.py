import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(266,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(266,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def sale():
    d=uniform()
    d['hour_k'][14,:,0:3]=False
    d['k'][14,0:3]=False
    return d


def test_rebuild():
    d=sale()
    d['hour_k'][15,0,0]=False
    d['c'][15,0]=101
    a=example(d,'A',ev)
    assert not a['team'][15].any() and a['team'][16,0]
    assert example(d,'G',ev)['team'][16,1]


def test_positive():
    d=sale()
    d['hh'][15:,1]=.97
    d['c'][15,0]=103
    d['hh'][16:,2]=.98
    a=example(d,'B',ev)
    assert a['reasons'][16,0]==3
    assert a['team'][17,2] and not a['team'][17,1]
    assert example(d,'I',ev)['team'][16,1]


def test_no_buy():
    d=sale()
    d['hour_k'][15,:,0]=d['k'][15,0]=False
    d['hh'][15,0]=.1
    d['hh'][15,3]=.99
    assert example(d,'C',ev)['team'][16,3]
    assert example(d,'J',ev)['team'][16,1]


def test_still_held():
    d=sale()
    d['hour_k'][14,:,2]=d['k'][14,2]=True
    assert example(d,'A',ev)['team'][15].sum()==3
