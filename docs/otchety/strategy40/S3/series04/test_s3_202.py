import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(202,market(),cuts=(12,28,63))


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
    return compare(202,d,data(d),(r,m),k,lag)


def test_twice():
    d=uniform()
    for i in (13,16):
        d['hour_k'][i,:,0]=False
        d['hour_o'][i,2,0]=90
    events=[(12,[0]),(15,[0]),(19,[]),(20,[0])]
    a=example(d,'A',events)
    assert a['fills'][9*14+2,0]==1
    assert a['reasons'][17,0]==2 and a['fills'][9*20+2,0]==1
    assert not example(d,'E',events)['team'][14,0]


def test_touch():
    d=uniform()
    events=[(12,[0])]
    d['hour_k'][13,:,0]=False
    d['hour_c'][14,:,0]=101
    d['hour_c'][14,2,0]=100
    assert not example(d,'B',events)['team'][15,0]
    d['hour_o'][14,2,0]=d['hour_c'][14,2,0]=np.nan
    assert example(d,'B',events)['team'][15,0]


def test_day_moves():
    d=uniform()
    events=[(12,[0])]
    d['hour_c'][12,8,0]=120
    d['hour_o'][13,0,0]=60
    d['hour_k'][13,:,0]=False
    d['hour_o'][13,2,0]=60
    d['hour_k'][16,:,0]=False
    d['hour_o'][16,2,0]=95
    for k in 'CF':
        x=example(d,k,events)
        assert x['fills'][14*9+2,0]==1
        assert x['team'][17,0]==(k=='C')
