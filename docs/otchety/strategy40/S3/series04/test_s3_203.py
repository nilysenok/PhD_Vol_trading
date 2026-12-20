import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(203,market(),cuts=(12,28,63))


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
    return compare(203,d,data(d),(r,m),k,lag)


def test_priority():
    d=uniform()
    events=[(12,[0]),(14,[0,1])]
    d['hour_k'][13,:7,0]=False
    a=example(d,'A',events)
    assert a['reasons'][14,0]==2 and a['reasons'][15,0]==1
    assert a['fills'][9*14+2,1]==1
    assert example(d,'B',events)['team'][14,0]


def test_wait():
    d=uniform()
    events=[(12,[0,1])]
    d['hour_k'][13,:,0]=False
    for name in ('hour_o','hour_c'):
        d[name][12:14,:,1]=np.nan
    assert example(d,'B',events)['reasons'][14,0]==2
    d['hour_o'][13,1,1]=d['hour_c'][13,1,1]=100
    d['hour_k'][13,1:,1]=False
    assert example(d,'B',events)['team'][14,0]


def test_owner():
    d=uniform()
    events=[(12,[0,1]),(14,[0,1]),(16,[0]),(17,[0,1])]
    d['hour_k'][13:18,:,0]=False
    d['hour_k'][14,:,1]=False
    a=example(d,'C',events)
    assert list(a['team'][14:18,0])==[False,True,False,False]
    d['hour_k'][13,:,1]=False
    assert not example(d,'C',events)['team'][15,0]


def test_new_buyer():
    d=uniform()
    events=[(12,[0,1])]
    d['hour_k'][13:17,:,0]=False
    d['hour_k'][12:14,:,1]=False
    d['hour_k'][15,:,1]=False
    assert example(d,'F',events)['team'][16,0]
    assert not example(d,'C',events)['team'][16,0]
