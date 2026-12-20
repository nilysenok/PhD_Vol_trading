import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(256,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(256,d,data(d),(r,m),k,lag)


def test_strict():
    d=uniform()
    ev=[(12,[0]),(127,[0,1])]
    d['passed'][126,2]=False
    d['hh'][127:,3]=1
    d['c'][128,3]=101
    assert example(d,'G',ev)['team'][128,3]
    a=example(d,'A',ev)
    assert not a['team'][128,3] and a['team'][129,3]
    d['fresh'][4:9,3]=False
    assert not example(d,'A',ev)['team'][129,3]


def test_gate():
    d=uniform()
    ev=[(12,[2]),(14,[0])]
    d['passed'][13,1:3]=False
    d['hh'][14,1]=.1
    assert set(np.flatnonzero(example(d,'E',ev)['team'][14]))=={0,3,4}
    assert set(np.flatnonzero(example(d,'F',ev)['team'][14]))=={0,3}
    assert example(d,'B',ev)['team'][15,1]
    assert example(d,'I',ev)['reasons'][15,1]==3
    assert not example(d,'I',ev)['team'][16,1]


def test_both_ranks():
    d=uniform()
    ev=[(12,[1]),(14,[0,2])]
    d['passed'][13,1]=False
    d['hh'][14,3]=.99
    d['c'][13,3]=90
    assert not example(d,'C',ev)['team'][15,3]
    assert example(d,'J',ev)['team'][15,3]
    d['c'][14,3]=120
    assert example(d,'C',ev)['team'][15,3]
    d['fresh'][8,3]=False
    assert not example(d,'J',ev)['team'][15,3]
