import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(204,market(),cuts=(12,28,63))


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
    return compare(204,d,data(d),(r,m),k,lag)


def test_neighbors():
    d=uniform()
    events=[(12,[0,1])]
    d['hour_k'][13,:,0]=False
    d['hour_k'][14,2:4,1]=False
    assert not example(d,'A',events)['team'][15,0]
    assert example(d,'B',events)['team'][15,0]
    d['hour_k'][13,6:,1]=False
    d['hour_k'][14,:2,1]=False
    assert example(d,'E',events)['team'][15,0]
    assert not example(d,'B',events)['team'][15,0]
    d['hour_k'][14,:,1]=False
    assert example(d,'A',events)['team'][15,0]


def test_common_sale():
    d=uniform()
    events=[(12,[0,1])]
    d['hour_k'][13,:,:2]=False
    d['hour_c'][14,3,:2]=101
    d['hour_c'][15,4,0]=np.nan
    d['hour_o'][15,4,0]=np.nan
    d['hour_c'][15,4,1]=102
    r=example(d,'C',events)
    assert not r['team'][14:16,:2].any()
    assert r['team'][16,1] and not r['team'][16,0]
    assert r['team'][17,0]
    f=example(d,'F',events)
    assert f['team'][14,0] and not f['team'][14,1]


def test_single():
    d=uniform()
    d['hour_k'][13,:,0]=False
    for k in 'CF':
        assert example(d,k,[(12,[0])])['team'][14,0]
    assert not example(d,'D',[(12,[0])])['team'][14,0]
