import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(205,market(),cuts=(12,28,63))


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
    return compare(205,d,data(d),(r,m),k,lag)


def test_composition():
    d=uniform()
    d['hour_k'][13:19,:,0]=False
    e=[(12,[0,1]),(14,[0,1]),(15,[0,1,2]),(16,[0,1]),(17,[0,2]),(18,[0,1])]
    a=example(d,'A',e)
    assert list(a['team'][14:17,0])==[False,True,True]
    assert example(d,'E',e)['team'][14,0]
    f=example(d,'F',e)
    assert not f['team'][14:17,0].any() and f['team'][17:19,0].all()


def test_pair():
    d=uniform()
    d['hour_k'][13:15,:,0]=False
    e=[(12,[0,1,2]),(16,[0,1])]
    assert example(d,'B',e)['team'][16,0]
    assert not example(d,'B',[(12,[0,1])])['team'][16,0]
    assert not example(d,'B',[(12,[0,1,2]),(14,[0]),(15,[0,1,2])])['team'][16,0]


def test_missing_neighbor_high():
    d=uniform()
    d['hour_k'][13:18,:,0]=False
    d['hour_c'][13,8,0]=110
    d['hour_c'][14,0,0]=d['hour_o'][14,0,0]=np.nan
    d['hour_c'][14,4,0]=110
    d['hour_c'][15,6,0]=111
    r=example(d,'C',[(12,[0,1]),(14,[0]),(16,[0,1])])
    assert list(r['team'][14:18,0])==[False,False,True,True]
