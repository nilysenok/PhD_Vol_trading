import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(302,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(302,d,data(d),(r,m),k,lag)


ev=[(12,[0])]


def test_two():
    d=uniform()
    d['c'][[12,14,16],0]=99
    a=example(d,'A',ev)
    assert list(a['reasons'][13:17,0])==[1,3,1,2]
    assert (a['fills'][:,0]>0).sum()==2
    assert (example(d,'D',ev)['reasons']==1).sum()==1
    assert (example(d,'G',ev)['reasons']==1).sum()==3


def test_sale():
    d=uniform()
    d['hour_o'][12,2,0]=103
    d['c'][13:16,0]=[103,99,101]
    d['hour_o'][15,0,0]=98
    d['c'][16,0]=103
    assert list(example(d,'B',ev)['reasons'][13:18,0])==[1,3,1,2,3]
    d['hour_o'][15,0,0]=101
    assert example(d,'B',ev)['reasons'][16,0]==3


def test_high():
    d=uniform()
    d['c'][12:20,0]=[105,100,106,103,100,105,106,107]
    a=example(d,'C',ev)
    assert list(a['reasons'][14:21,0])==[1,3,0,1,2,0,3]
    d['hour_k'][16,:,0]=False
    d['k'][16,0]=False
    assert not example(d,'C',ev)['reasons'][17,0]
