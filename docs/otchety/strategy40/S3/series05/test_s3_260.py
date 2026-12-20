import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(260,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(260,d,data(d),(r,m),k,lag)


ev = [(12,[0]),(14,[0,1,2])]


def test_simultaneous():
    d=uniform()
    d['hh'][14:,2]=.01
    d['hh'][15:,0]=.02
    d['passed'][15:, [0,2]]=False
    a=example(d,'B',ev)
    assert a['reasons'][16,2]==3 and a['reasons'][16,0]==5
    assert a['reasons'][17,0]==3
    assert example(d,'I',ev)['reasons'][16,0]==3


def test_recovery():
    d=uniform()
    d['k'][:,1]=d['hour_k'][:,:,1]=False
    d['hh'][14,1]=.01
    d['passed'][15,1]=False
    d['fresh'][16,1]=False
    a=example(d,'C',ev)
    assert a['reasons'][15,1]==2 and a['reasons'][19,1]==4
    assert example(d,'J',ev)['reasons'][18,1]==4
    assert example(d,'A',ev)['reasons'][16,1]==1


def test_held():
    d=uniform()
    d['passed'][14:,2]=False
    d['hour_k'][15:,:,2]=d['k'][15:,2]=False
    assert example(d,'A',ev)['reasons'][16,2]==1
    assert example(d,'G',ev)['reasons'][15,2]==1
    assert example(d,'E',ev)['team'][16,2]


def test_only_rate():
    d=uniform()
    d['k'][:,2]=d['hour_k'][:,:,2]=False
    d['passed'][14,2]=False
    q=example(d,'C',ev)
    assert q['reasons'][16,2]==4
