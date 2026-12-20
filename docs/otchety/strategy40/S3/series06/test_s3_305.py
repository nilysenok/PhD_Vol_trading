import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(305,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(305,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_older():
    d=uniform()
    d['c'][12,:2]=98
    for name in ('A','D'):
        a=example(d,name,ev)
        assert list(a['reasons'][13,:3])==[1,int(name=='D'),0]
        assert a['reasons'][14,0]==3
    assert example(d,'G',ev)['reasons'][14,0]==2


def test_collective():
    d=uniform()
    d['c'][12,:3]=97
    d['c'][13,0]=97
    d['c'][14,:3]=102
    b=example(d,'B',ev)
    assert list(b['reasons'][13,:3])==[0,1,1]
    assert list(b['reasons'][14:16,1])==[2,3]
    assert list(example(d,'E',ev)['reasons'][13,:3])==[1,1,1]


def test_younger():
    d=uniform()
    d['c'][12:14,0]=98
    d['c'][12,2]=97
    a=example(d,'C',ev)
    assert list(a['reasons'][13,:3])==[0,0,1]
    assert a['reasons'][14,2]==3
    d['fresh'][13,0]=False
    assert example(d,'C',ev)['reasons'][14,2]==2
