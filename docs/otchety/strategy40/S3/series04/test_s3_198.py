import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(198,market(),cuts=(12,28,63))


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
    return compare(198,d,data(d),(r,m),k,lag)


def test_session_and_repeat():
    events=[(12,[0]),(14,[]),(16,[0]),(17,[0]),(18,[]),(19,[0])]
    d=uniform()
    d['hour_k'][14,:,0]=False
    assert example(d,'A',events)['team'][16,0]
    assert example(d,'C',events)['team'][16,0]
    d['hour_o'][14,3,0]=np.nan
    sim=example(d,'A',events)
    assert not sim['team'][16:18,0].any()
    assert sim['team'][19,0]


def test_continuous():
    events=[(12,[0]),(14,[]),(16,[0])]
    d=uniform()
    d['hour_c'][13,1,0]=110
    d['hour_c'][15,8,0]=110
    d['hour_c'][16,8,0]=111
    b=example(d,'B',events)
    assert not b['team'][16,0] and b['team'][17,0]
    d['hour_k'][15,1,0]=False
    assert not example(d,'B',events)['team'][17,0]


def test_delayed_sale():
    events=[(12,[0]),(14,[]),(16,[0])]
    d=uniform()
    d['hour_k'][14,:3,0]=False
    d['hour_o'][14,1:3,0]=np.nan
    for key in 'ACDEF':
        x=example(d,key,events,(1,2))
        assert x['fills'][9*14+3,0]==-1
        assert x['team'][16,0]==(key in 'DF')
    d['hour_k'][13,8,0]=False
    assert example(d,'E',events,(1,2))['team'][16,0]
