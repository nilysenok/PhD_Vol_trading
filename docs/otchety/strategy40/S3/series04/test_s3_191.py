import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(191,market(),cuts=(12,28,63))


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
    return compare(191,d,data(d),(r,m),k,lag)


def test_handoff():
    events=[(12,[0]),(14,[1]),(16,[0]),(17,[0]),(18,[1]),(19,[0])]
    d=uniform()
    a,b,c=(example(d,k,events) for k in 'ABC')
    assert not a['team'][16:,0].any()
    assert b['fills'][16*9+2,0]==1
    assert not c['team'][16:18,0].any() and c['team'][19,0]
    d['c'][16,0]=101
    assert example(d,'A',events)['team'][17,0]
    d['hour_k'][14,3,0]=False
    assert example(d,'C',events)['team'][16,0]
    assert not example(d,'F',events)['team'][16,0]


def test_prior_k_and_missing_sale():
    events=[(12,[0]),(14,[1]),(16,[0])]
    d=uniform()
    d['c'][15,0]=99
    d['hour_k'][13,8,0]=False
    d['hour_k'][14,:5,0]=False
    d['hour_o'][14,:5,0]=np.nan
    a,b=(example(d,k,events) for k in 'AB')
    assert a['fills'][14*9+5,0]==-1
    assert a['reasons'][16,0]==2 and b['reasons'][16,0]==4
    assert not b['team'][16,0] and b['team'][17,0]


def test_restricted_order_expires():
    d=uniform()
    events=[(12,[0]),(14,[]),(16,[0])]
    d['c'][15,0]=105
    d['hour_k'][16,:8,0]=False
    a=example(d,'A',events)
    assert a['orders'][16*9+8,0]==1
    assert not a['team'][17,0] and not a['fills'][17*9,0]


def test_cycles():
    from reentry4 import cycles
    d=uniform()
    events=[(12,[0]),(14,[]),(16,[0])]
    d['hour_k'][17,1:7,0]=False
    a=example(d,'A',events)
    x={'state':data(d)['k'],'main_fills':a['fills']}
    p=cycles(x,a['team'].repeat(9,axis=0))
    assert p==[(14,0,1,False,False,False)]
    a=example(d,'B',events)
    x['main_fills']=a['fills']
    q=cycles(x,a['team'].repeat(9,axis=0))
    assert q[:2]==[(14,0,1,True,True,False),(17,0,2,True,False,False)]
