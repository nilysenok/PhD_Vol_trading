import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(209,market(),cuts=(12,28,63))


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
    return compare(209,d,data(d),(r,m),k,lag)


def evidence(d,key):
    return example(d,key,[(12,[0]),(16,[1])])['team'][16,0]


def test_partial_first():
    d=uniform()
    d['hour_k'][12,:,0]=False
    d['hour_k'][12,7,0]=True
    assert evidence(d,'B') and evidence(d,'A') and evidence(d,'F')
    assert not evidence(d,'E')
    d['hour_o'][12,7,0]=d['hour_c'][12,7,0]=np.nan
    d['hour_k'][12,7,0]=False
    assert evidence(d,'E') and not evidence(d,'B')


def test_return():
    d=uniform()
    d['hour_k'][13,:,0]=False
    d['hour_o'][13,2,0]=110
    assert evidence(d,'C') and evidence(d,'F')
    assert all(not evidence(d,k) for k in 'ABE')
    d['hour_o'][13,2,0]=100
    assert not evidence(d,'C')


def test_preserved():
    d=uniform()
    e=[(12,[0]),(13,[1]),(14,[0]),(15,[1])]
    a=example(d,'A',e)
    assert a['team'][13,0] and not a['team'][15,0]
    assert example(d,'E',e)['team'][15,0]
    assert not example(d,'C',e)['team'][15,0]
