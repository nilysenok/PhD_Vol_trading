import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(289,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(289,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2])]


def test_survivor():
    d=uniform()
    d['hour_k'][13:15,:,1:3]=False
    d['k'][13:15,1:3]=False
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    assert not example(d,'A',[(12,[0,1])])['reasons'].any()


def test_half():
    d=uniform()
    d['hour_k'][13:15,:,8:]=False
    d['k'][13:15,8:]=False
    d['c'][13:16,0]=[99,100,101]
    assert list(example(d,'B',ev)['reasons'][14:17,0])==[1,2,3]
    d['hour_k'][13:15,:,8]=True
    d['k'][13:15,8]=True
    assert not example(d,'B',ev)['reasons'].any()


def test_outside():
    d=uniform()
    d['c'][12,3]=101
    d['c'][13,0]=99
    d['c'][14,2]=101
    d['c'][15,4]=101
    events=ev+[(15,[0])]
    assert list(example(d,'C',events)['reasons'][14:17,0])==[1,2,3]
    d['fresh'][12,16]=False
    assert not example(d,'C',events)['reasons'][14,0]
