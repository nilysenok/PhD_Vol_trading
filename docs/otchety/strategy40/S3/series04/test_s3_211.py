import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(211,market(),cuts=(12,28,63))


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
    return compare(211,d,data(d),(r,m),k,lag)


def test_activation():
    e=[(12,[0,1,2]),(14,[0,1,2])]
    d=uniform()
    d['hour_k'][12,:2,2]=False
    assert example(d,'A',e)['team'][13,2]
    assert not example(d,'A',e,(2,1))['team'][13,2]
    assert not example(d,'C',e)['team'][13,2]
    assert example(d,'F',e)['team'][14,2]
    d['hour_k'][11,0,2]=False
    d['hour_k'][12,:,2]=True
    assert example(d,'C',e)['team'][13,2]
    assert not example(d,'A',e)['team'][13,2]


def test_diverge():
    d=uniform()
    e=[(12,[0,1,2])]
    d['c'][13,:2]=[101,99]
    assert example(d,'B',e)['team'][14,2]
    d['fresh'][12,0]=False
    assert not example(d,'B',e)['team'][14,2]


def test_rotation():
    d=uniform()
    d['hour_k'][12,:,2]=False
    e=[(12,[0,1,2]),(14,[0,1,2]),(15,[1,2,3])]
    f=example(d,'F',e)
    assert not f['team'][14,2]
    assert example(d,'A',e)['team'][14,2]
    for k in 'DE':
        assert example(d,k,e)['team'].sum(1).max()==2
