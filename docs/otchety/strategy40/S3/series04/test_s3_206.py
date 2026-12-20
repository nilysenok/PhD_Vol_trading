import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(206,market(),cuts=(12,28,63))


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
    return compare(206,d,data(d),(r,m),k,lag)


def test_recovery():
    d=uniform()
    events=[(12,[0])]
    d['hour_k'][13,:,0]=False
    d['hour_o'][13,0,0]=120
    d['hour_o'][13,2,0]=110
    d['hour_c'][13,8,0]=150
    d['hour_c'][15,8,0]=110
    assert list(example(d,'A',events)['team'][14:17,0])==[False,False,True]
    assert example(d,'D',events)['team'][14,0]


def test_night():
    d=uniform()
    events=[(12,[0])]
    d['hour_k'][14,:,0]=False
    d['hour_o'][13,0,0]=90
    d['hour_o'][14,0,0]=120
    d['hour_o'][14,2,0]=110
    assert not example(d,'B',events)['team'][15,0]
    assert example(d,'E',events)['team'][15,0]
    d['hour_div'][:]=1000
    assert not example(d,'B',events)['team'][15,0]


def test_morning():
    d=uniform()
    events=[(12,[0])]
    d['hour_k'][13,8,0]=False
    d['hour_k'][14,:,0]=False
    assert not example(d,'C',events)['team'][15,0]
    assert example(d,'F',events)['team'][15,0]
    assert example(d,'C',events,(1,2))['team'][15,0]
    d['hour_o'][14,0,0]=d['hour_c'][14,0,0]=np.nan
    assert example(d,'F',events,(1,2))['team'][15,0]
