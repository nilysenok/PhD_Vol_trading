import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(244,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(244,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[0,3,4])]


def pair():
    d=uniform()
    d['hh'][13:,3:5]=[.99,.98]
    d['hour_k'][:19,:,3:5]=False
    return d


def test_reversal():
    d=pair()
    d['hh'][14:,3]=.81
    d['hh'][15:,3]=.60
    assert example(d,'A',EVENTS)['team'][15,3]
    assert not example(d,'G',EVENTS)['team'][15,3]
    assert not example(d,'A',EVENTS)['team'][16,3]
    d['hour_k'][14,:,3]=True
    assert example(d,'A',EVENTS)['team'][16,3]


def test_some():
    d=pair()
    d['hh'][14:17,3]=[.84,.77,.84]
    b=example(d,'B',EVENTS)
    assert b['team'][15:18,3].tolist()==[True,False,True]
    assert not example(d,'I',EVENTS)['team'][15,3]
    assert not example(d,'E',EVENTS)['team'][15,3]


def test_wait_sale():
    d=pair()
    d['hour_c'][14,:,1]=d['hour_o'][14,:,1]=np.nan
    c=example(d,'C',EVENTS)
    assert c['team'][15,4] and not c['team'][15,3]
    assert c['team'][16,3] and c['fills'][9*15,1]==-1
    assert example(d,'J',EVENTS)['team'][15,3]
    assert example(d,'F',EVENTS)['team'][15,3]
    d['hour_c'][14,0,1]=d['hour_o'][14,0,1]=100
    assert example(d,'C',EVENTS)['team'][15,3]
    assert not example(d,'C',EVENTS,(1,2))['team'][15,3]
