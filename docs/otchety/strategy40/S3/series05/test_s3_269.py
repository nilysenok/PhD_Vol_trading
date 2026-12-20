import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(269,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(269,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_back():
    d=uniform()
    d['hh'][14,3]=.99
    a=example(d,'A',ev)
    assert a['reasons'][15,3]==1 and a['reasons'][16,2]==3
    d['hour_k'][15,4:,3]=d['k'][15,3]=False
    assert example(d,'A',ev)['reasons'][16,3]==4


def test_month():
    d=uniform()
    d['hour_k'][14,3,2]=False
    d['month'][16:]=1
    short=[(12,[0,1])]
    a=example(d,'B',short)
    assert a['reasons'][15,2]==1 and a['reasons'][16,2]==5
    d['hour_k'][15,:,2]=d['k'][15,2]=False
    assert not example(d,'B',short)['team'][16,2]
    assert example(d,'E',short)['team'][16,2]


def test_no_repeat():
    d=uniform()
    d['hour_k'][14,3,2]=False
    d['hour_k'][15,4:,2]=d['k'][15,2]=False
    d['hour_k'][16,6,3]=False
    a=example(d,'B',[(12,[0,1])])
    assert a['reasons'][16,2]==4 and not a['team'][17,3]


def test_two_failures():
    d=uniform()
    d['hh'][14:,3]=.99
    d['passed'][15:,2]=False
    d['hh'][16:,4]=1
    r=example(d,'C',ev)
    assert r['team'][15,2] and not r['team'][16,2]
    assert r['team'][16].sum()==2 and r['team'][17,4]
    assert example(d,'J',ev)['team'][16,3]
    assert example(d,'F',ev)['team'][15,3]
