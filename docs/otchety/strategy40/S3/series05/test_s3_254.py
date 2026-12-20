import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(254,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(254,d,data(d),(r,m),k,lag)


events = [(12,[1,2]),(14,[0,1,2])]


def wait():
    d=uniform()
    d['hour_k'][:,:,0]=d['k'][:,0]=False
    d['hh'][12,3]=.94
    d['hh'][14:,0]=.01
    return d


def test_overrun():
    d=wait()
    for k in 'AEGI':
        assert example(d,k,events)['team'][15,3]
    assert not example(d,'D',events)['team'][15,3]
    d['hour_k'][14,2,3]=False
    assert not example(d,'A',events)['team'][15,3]
    assert example(d,'G',events)['team'][15,3]


def test_price_memory():
    d=wait()
    d['hour_c'][14,1:,3]=105
    d['hour_c'][15,:,3]=101
    d['hour_c'][16,1,3]=100
    a=example(d,'B',events)
    assert a['reasons'][15,3]==5 and a['reasons'][17,3]==3
    assert example(d,'I',events)['team'][15,3]
    d['hour_k'][15,:,0]=True
    assert example(d,'B',events)['reasons'][16,0]==4


def test_promotion():
    d=wait()
    d['hh'][14,0]=.99
    d['hh'][14,3]=.66
    d['hh'][15,3]=.85
    assert example(d,'J',events)['team'][16,3]
    assert not example(d,'C',events)['team'][16,3]
    d['hh'][14,3]=.8
    assert example(d,'C',events)['team'][16,3]


def test_paid_before_loss():
    d=wait()
    d['hour_k'][:,:,0]=d['k'][:,0]=True
    for k in 'ABCEFGIJ':
        a=example(d,k,events,(2,2))
        assert a['team'][15,0] and a['reasons'][15,0]==4
