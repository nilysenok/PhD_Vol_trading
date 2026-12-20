import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(258,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(258,d,data(d),(r,m),k,lag)


ev=[(12,[0]),(14,[0,1,2])]


def signal(d,i,j,h):
    d['hour_k'][i,h-1,j]=False


def test_oldest():
    d=uniform()
    signal(d,14,4,1)
    signal(d,14,3,2)
    assert example(d,'A',ev)['team'][15,4]
    assert example(d,'D',ev)['team'][15,3]
    signal(d,14,6,1)
    d['hour_k'][14,0,4]=True
    assert example(d,'E',ev)['team'][15,6]
    assert not example(d,'A',ev)['team'][15,6]


def test_simultaneous():
    d=uniform()
    d['hh'][14:,3:5]=.99
    signal(d,14,4,1)
    signal(d,15,4,1)
    signal(d,15,1,1)
    signal(d,15,3,5)
    assert example(d,'I',ev)['team'][16,4]
    a=example(d,'B',ev)
    assert a['reasons'][15,2]==2 and a['team'][16,3]
    assert not a['team'][16,4]


def test_sale():
    d=uniform()
    d['hh'][14,1]=.99
    signal(d,14,4,1)
    d['hour_k'][15,1:,1]=False
    d['k'][15,1]=False
    a=example(d,'C',ev)
    assert a['reasons'][15,0]==2 and a['team'][16,4] and not a['team'][16,1]
    d['hour_k'][14,0,4]=True
    assert example(d,'C',ev)['reasons'][16,1]==5
