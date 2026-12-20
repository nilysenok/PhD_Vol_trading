import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(219,market(),cuts=(12,28,63))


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
    return compare(219,d,data(d),(r,m),k,lag)


def release(d,key,lag=(1,1)):
    return example(d,key,[(12,[0,1,2]),(14,[1,2,3]),(19,[0,1,2])],lag)


def test_lag():
    d=uniform()
    d['hour_o'][14,:,0]=d['hour_c'][14,:,0]=np.nan
    assert release(d,'E')['team'][15,3]
    for lag in ((1,1),(2,2)):
        a=release(d,'A',lag)
        assert not a['team'][15,3] and a['team'][16,3]
        assert a['fills'][9*15,0]==-1
    d['hour_o'][15:19,:,0]=d['hour_c'][15:19,:,0]=np.nan
    assert not release(d,'A')['team'][14:20,3].any()


def test_high():
    d=uniform()
    assert not release(d,'B')['team'][15,3]
    d['hour_c'][14,8,3]=101
    assert release(d,'B')['team'][15,3]
    d['hour_c'][14,8,3]=100
    d['hour_k'][15,:,3]=False
    assert release(d,'B')['team'][17,3]


def test_alt():
    d=uniform()
    d['hour_k'][13,:,4]=False
    d['hour_c'][14,8,3]=99
    assert release(d,'C')['team'][15,4]
    assert release(d,'C',(1,2))['team'][15,3]
    assert release(d,'F')['team'][15,0]
