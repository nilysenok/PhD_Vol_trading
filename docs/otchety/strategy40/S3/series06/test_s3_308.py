import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(308,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(308,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_rank():
    d=uniform()
    d['c'][12:16,0]=[101,100,101,102]
    assert not example(d,'A',ev)['reasons'].any()
    assert example(d,'D',ev)['reasons'][14,0]==1
    d['hh'][13,1]=.91
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]


def test_faster():
    d=uniform()
    d['c'][13,:3]=[99,101,102]
    d['passed'][13,0]=False
    assert example(d,'B',ev)['reasons'][15,0]==3
    d['fresh'][14,1]=False
    assert example(d,'B',ev)['reasons'][15,0]==2
    d['c'][13,2]=100
    assert example(d,'B',ev)['reasons'][14,0]==0
    assert example(d,'E',ev)['reasons'][14,0]==1


def test_width():
    d=uniform()
    d['c'][14:17,0]=[98,100,101]
    d['k'][14,15]=False
    assert list(example(d,'C',ev)['reasons'][15:18,0])==[1,2,3]
    d['k'][13:15,16]=False
    assert not example(d,'C',ev)['reasons'].any()
    assert example(d,'F',ev)['reasons'][15,0]==1
