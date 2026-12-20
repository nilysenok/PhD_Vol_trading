import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(201,market(),cuts=(12,28,63))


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
    return compare(201,d,data(d),(r,m),k,lag)


def closed():
    d=uniform()
    d['hour_c'][12,5,0]=120
    d['hour_k'][13,:,0]=False
    d['hour_o'][13,2,0]=95
    d['hour_c'][13,2:,0]=105
    return d,[(12,[0]),(16,[0]),(20,[]),(21,[0])]


def test_conditions():
    d,events=closed()
    d['hour_c'][14,:,0]=94
    d['hour_c'][15,:,0]=98
    d['hour_c'][16,:,0]=100
    d['hour_c'][17,:,0]=101
    d['hour_c'][18,:,0]=121
    for k,i in zip('ABCDEF',(17,16,18,19,21,14)):
        x=example(d,k,events)
        assert not x['team'][14:i,0].any()
        assert x['fills'][9*i+2,0]==1


def test_new_k_confirmation():
    d,events=closed()
    d['hour_k'][14,:8,0]=False
    a=example(d,'A',events)
    assert a['reasons'][15,0]==2 and a['reasons'][16,0]==1


def test_cross_with_missing():
    d,events=closed()
    d['hour_c'][13,6:,0]=[92,np.nan,95]
    d['hour_o'][13,7,0]=np.nan
    assert example(d,'B',events)['team'][14,0]
    assert not example(d,'C',events)['team'][14,0]
