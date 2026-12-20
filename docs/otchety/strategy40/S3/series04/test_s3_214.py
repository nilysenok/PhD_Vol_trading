import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(214,market(),cuts=(12,28,63))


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
    return compare(214,d,data(d),(r,m),k,lag)


def shift(d,k,lag=(1,1)):
    d['hour_k'][12:14,:,2:4]=False
    e=[(12,[0,1,2]),(14,[0,1,3]),(19,[0,1,3])]
    return example(d,k,e,lag)


def test_separate():
    d=uniform()
    d['hour_k'][14,2,1]=False
    assert not shift(d,'A')['team'][15,3]
    assert shift(d,'E')['team'][15,3]
    assert shift(d,'A')['team'][19,3]
    assert shift(d,'D')['team'][14,3]


def test_empty():
    d=uniform()
    d['hour_k'][14:16,:,2]=False
    d['hour_o'][14,0,2]=d['hour_c'][14,0,2]=np.nan
    x=shift(d,'B')
    assert not x['team'][15,3] and x['team'][16,3]


def test_wait():
    for lag in ((1,1),(2,2)):
        d=uniform()
        f=shift(d,'C',lag)
        assert f['team'][14,2] and f['team'][15,3]
        assert f['fills'][9*14:9*15,2].sum()==1
        assert f['fills'][9*15:9*16,2].sum()==-1
        assert f['held'].sum(1).max()<=3


def test_replaced():
    d=uniform()
    d['hour_k'][14,:,:2]=False
    d['hour_k'][14:16,:,3]=False
    assert not shift(d,'C')['team'][17,3]
    assert shift(d,'F')['team'][17,3]
