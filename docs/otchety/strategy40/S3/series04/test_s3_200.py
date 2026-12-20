import numpy as np
import flow4
from capacity4 import check,compare
from livecheck3 import market,data


def test_future():
    check(200,market(),cuts=(12,28,63))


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
    return compare(200,d,data(d),(r,m),k,lag)


def test_selling_and_recovery():
    d=uniform()
    events=[(12,[0]),(22,[1])]
    d['hour_c'][13,5,0]=110
    d['hour_k'][14:18,:,0]=False
    d['hour_c'][19,2,0]=110
    d['hour_k'][13:15,:,1:3]=False
    d['hour_c'][15,0,2]=102
    for k,j in (('B',2),('F',1)):
        x=example(d,k,events)
        assert not x['team'][15].any()
        assert x['fills'][9*16+2,j]==1 and x['team'][19,0]
    assert example(d,'A',events)['team'][20,0]
    assert not example(d,'A',events)['team'][19,0]


def test_denial():
    d=uniform()
    events=[(12,[0,1,2]),(14,[0,1,3])]
    d['hour_o'][14,:,2]=np.nan
    d['hour_o'][15,:4,2]=np.nan
    d['hour_k'][14,4:,0]=False
    prior=example(d,'C',events)
    assert prior['fills'][9*14+6,3]==1 and prior['reasons'][15,3]==0
    d['hour_o'][14,6:,3]=np.nan
    a=example(d,'C',events)
    assert a['denied'][9*14+2,3]
    assert a['reasons'][15,3]==4
    assert a['fills'][9*15+2,3]==1
    assert a['team'][16,0]
    d['hour_o'][14,:,2]=100
    assert not example(d,'C',events)['denied'].any()


def test_no_opening_does_not_count():
    d=uniform()
    d['hour_o'][14,2,3]=np.nan
    events=[(12,[0,1,2]),(14,[0,1,3])]
    x=example(d,'C',events)
    assert not x['denied'].any() and not x['fills'][9*14+2,3]
