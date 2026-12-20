import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(309,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(309,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_lock():
    d=uniform()
    d['c'][12:17,0]=[101,100,102,101,103]
    a=example(d,'A',ev)
    assert list(a['reasons'][14:19,0])==[1,3,1,2,0]
    assert example(d,'D',ev)['reasons'][16,0]==0
    assert example(d,'A',ev+[(17,[1,2])])['reasons'][17,0]==4


def test_order():
    d=uniform()
    d['c'][12,:3]=102
    d['c'][14:17,:3]=103
    b=example(d,'B',ev)
    assert list(b['reasons'][14,:3])==[1,1,1]
    assert list(b['reasons'][15,:3])==[3,2,2]
    assert list(b['reasons'][16,:3])==[0,3,0]
    assert b['reasons'][17,2]==3
    assert list(example(d,'E',ev)['reasons'][15,:3])==[3,3,3]


def test_chance():
    d=uniform()
    d['hh'][13,1]=.91
    d['c'][13:15,1]=101
    d['c'][15,0]=102
    assert list(example(d,'C',ev)['reasons'][14:17,0])==[1,2,0]
    assert list(example(d,'F',ev)['reasons'][14:17,0])==[1,2,3]
    d['c'][14,0]=102
    assert example(d,'C',ev)['reasons'][15,0]==3
