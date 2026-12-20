import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(243,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(243,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[1,2,3]),(16,[1,2,4])]


def test_active():
    d=uniform()
    d['hour_k'][:15,:,0]=False
    a=example(d,'A',EVENTS)
    assert a['team'][14:16,0].all() and not a['team'][16,0]
    assert a['fills'][9*15+2,0]==1
    d['hour_k'][15,:,0]=False
    assert example(d,'A',EVENTS)['team'][16,0]
    assert not example(d,'G',EVENTS)['team'][16,0]


def test_expiry():
    d=uniform()
    d['hour_k'][:14,:,0]=False
    d['hour_o'][14,2:,0]=d['hour_c'][14,2:,0]=np.nan
    a=example(d,'A',EVENTS)
    assert a['expired'][9*14+2,0]
    assert not a['team'][15,0]
    assert example(d,'D',EVENTS)['team'][15,0]


def test_pending():
    d=uniform()
    d['hour_k'][:14,:,0]=False
    d['hour_k'][13,8,0]=True
    d['hh'][13:,3]=.99
    d['hour_k'][14,:,0]=False
    a=example(d,'C',EVENTS)
    assert a['rolled'][9*14,0] and a['team'][15,0]
    assert not example(d,'E',EVENTS)['team'][14,0]
    assert not example(d,'J',EVENTS)['team'][15,0]


def test_near():
    d=uniform()
    d['hour_k'][:16,:,0]=False
    d['hh'][13:,0]=.12
    b=example(d,'B',EVENTS)
    assert b['team'][14,0] and not b['team'][15,0]
    assert not example(d,'I',EVENTS)['team'][14,0]
