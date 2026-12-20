import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(210,market(),cuts=(12,28,63))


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
    return compare(210,d,data(d),(r,m),k,lag)


def test_first():
    d=uniform()
    e=[(12,[0,1,2])]
    assert example(d,'D',e)['team'].sum(1).max()==1
    assert example(d,'E',e)['team'].sum(1).max()==2
    d['c'][13:15,:3]=[[99,99,102],[100,103,103]]
    r=example(d,'A',e)
    assert r['team'][14,2] and not r['team'][14,1]
    assert (r['held'].sum(1)<=2).all()
    assert not r['team'][13,2]
    d['fresh'][13,2]=False
    assert not example(d,'A',e)['team'][14,2]


def test_top():
    d=uniform()
    e=[(12,[0,1])]
    d['c'][13:15,:2]=[[99,99],[100,103]]
    assert not example(d,'A',e)['team'][15,1]
    for k in 'BCF':
        assert example(d,k,e)['team'][15,1]
    d['c'][14,0]=101
    assert not example(d,'B',e)['team'][15,1]


def test_rollover():
    d=uniform()
    d['c'][13:16,:3]=[[98,105,106],[100,104,101],[98,103,102]]
    e=[(12,[0,1,2]),(14,[0,1,2]),(15,[1,2])]
    for lag in ((1,1),(2,2)):
        r=example(d,'A',e,lag)
        assert r['team'][14,1] and not r['team'][15,2] and r['team'][16,2]
        assert not r['team'][15,0]
