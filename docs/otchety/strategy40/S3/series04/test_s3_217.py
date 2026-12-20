import numpy as np
import flow4
from tickets217 import check,compare
from livecheck3 import market,data


def test_future():
    check(217,market(),cuts=(12,28,63))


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
    return compare(217,d,data(d),(r,m),k,lag)


def test_expiration():
    d=uniform()
    e=[(12,[0])]
    d['hour_c'][12,2:,0]=d['hour_o'][12,2:,0]=np.nan
    d['hour_c'][13,8,0]=101
    a=example(d,'A',e)
    assert a['expired'][9*12+2,0] and not a['team'][13,0] and a['team'][14,0]
    assert not example(d,'E',e)['team'][14,0]
    d['hour_c'][12,8,0]=102
    d['hour_o'][12,8,0]=100
    assert example(d,'A',e)['reasons'][13,0]==6


def test_pending():
    d=uniform()
    d['hour_k'][12:14,:,0]=False
    d['hour_k'][13,8,0]=True
    d['hour_c'][15,8,0]=103
    e=[(12,[0,1]),(14,[0,2]),(17,[2]),(18,[0,2])]
    for lag in ((1,1),(2,2)):
        b=example(d,'B',e,lag)
        assert b['rolled'][9*14,0] and not b['team'][14:16,0].any()
        assert b['team'][16,0] and b['reasons'][16,0]==3
        f=example(d,'E',e,lag)
        assert not f['team'][16,0] and f['team'][18,0]


def test_extension():
    d=uniform()
    e=[(12,[0,1,2]),(14,[1,2,3]),(18,[1,2,3])]
    d['hour_k'][15,:,0]=False
    d['hour_c'][14,4,3]=99
    c=example(d,'C',e)
    assert c['reasons'][14,3]==4 and not c['team'][16,3]
    assert c['team'][18,3] and example(d,'F',e)['team'][16,3]
    d['hour_c'][14,4,3]=100
    assert example(d,'C',e)['team'][16,3]


def test_rejoin_pending():
    d=uniform()
    d['hour_k'][14,1:6,0]=False
    d['hour_o'][14,3:,0]=d['hour_c'][14,3:,0]=np.nan
    d['hour_k'][14,3:,0]=False
    x=example(d,'F',[(12,[0]),(14,[1]),(15,[0])])
    assert x['fills'][9*15,0]==-1
