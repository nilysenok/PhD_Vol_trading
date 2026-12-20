import numpy as np
import flow4
from capacity4 import check,compare
from livecheck3 import market,data


def test_future():
    check(216,market(),cuts=(12,28,63))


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
    return compare(216,d,data(d),(r,m),k,lag)


def queue():
    d=uniform()
    d['hour_k'][12,:,3:5]=False
    d['hour_k'][13:14,:2,4]=False
    d['hour_c'][13,0,3]=110
    d['hour_c'][13,2:,4]=120
    d['hour_c'][14:,:,4]=120
    d['hour_k'][15:,0:,0]=False
    return d


def run(d,k,lag=(1,1)):
    return example(d,k,[(12,[0,1,2]),(18,[0,1,2])],lag)


def test_select():
    d=queue()
    for k,j in zip('ABCEF',[3,4,4,3,4]):
        r=run(d,k)
        assert r['team'][16,j] and r['reasons'][16,j]==3
        assert not r['team'][18,j]
        assert r['fills'][9*16+2,j]==1
    assert run(d,'D')['team'][16,0]


def test_fresh():
    d=queue()
    d['hour_k'][14,:,3]=False
    d['hour_k'][15,:3,3]=False
    for lag in ((1,1),(2,2)):
        assert run(d,'A',lag)['team'][16,4]
        assert run(d,'E',lag)['team'][16,3]
        assert run(d,'D',lag)['team'][16,3]


def test_missing():
    d=queue()
    d['hour_c'][12,8,3]=d['hour_o'][12,8,3]=np.nan
    d['hour_c'][12,7,3]=98
    assert run(d,'B')['team'][16,3]
    d['hour_o'][15,:,0]=d['hour_c'][15,:,0]=np.nan
    d['hour_k'][14,8,0]=False
    assert run(d,'A')['team'][16,0]


def test_not_full():
    d=queue()
    d['hour_k'][12:14,:,1]=False
    assert not run(d,'A')['reasons'][14].any()
