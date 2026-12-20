import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(193,market(),cuts=(12,28,63))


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
    return compare(193,d,data(d),(r,m),k,lag)


def test_parts_and_capital():
    from capital4 import rebuild
    signal=np.zeros((18,5),bool)
    signal[8,:3]=True
    signal[9:,2:]=True
    ok=np.ones_like(signal)
    ok[13:15,0]=False
    p,amt,counts,used,carry=rebuild(signal,ok)
    assert np.isclose(p[1].sum()/17,1+2/189)
    assert used[9:].sum(1).max()==3 and carry[9:].sum(1).max()==3


def test_separated():
    d=uniform()
    events=[(12,[0]),(14,[1])]
    d['hour_o'][13,0,0]=110
    d['hour_o'][14,0,0]=97
    d['hour_c'][14,8,0]=98
    d['hour_o'][15,0,0]=97
    d['hour_c'][15,8,0]=90
    d['hour_o'][16,0,0]=80
    for key,i in zip('ABCEF',[16,16,17,15,15]):
        x=example(d,key,events)
        assert x['reasons'][i,0]==5
    assert example(d,'D',events)['team'][-1,0]


def test_no_credit_before_purchase():
    d=uniform()
    d['hour_o'][12,0,0]=110
    events=[(12,[0]),(14,[])]
    assert not example(d,'C',events)['team'][14,0]
    d['hour_o'][13,0,0]=105
    d['hour_o'][14,0,0]=np.nan
    d['hour_k'][14,:,0]=True
    for k in 'ABCEF':
        x=example(d,k,events)
        assert x['team'][14,0] and not x['team'][15,0]
    d['hour_c'][12,8,0]=np.nan
    assert not example(d,'C',events)['team'][14,0]
