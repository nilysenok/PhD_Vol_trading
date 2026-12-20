import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(215,market(),cuts=(12,28,63))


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
    return compare(215,d,data(d),(r,m),k,lag)


def test_release():
    d=uniform()
    e=[(12,[0,1,2])]
    d['hour_c'][12,8,0]=110
    d['hour_c'][14,8,0]=103
    assert list(example(d,'A',e)['team'][12:16,1])==[False,False,False,True]
    assert not example(d,'E',e)['team'][13,1]
    assert example(d,'E',e)['team'][14,1]
    d['hour_o'][13,3,0]=d['hour_c'][13,3,0]=np.nan
    assert not example(d,'E',e)['team'][14,1]
    d['hour_k'][13,:,1:]=False
    assert example(d,'A',e+[(14,[0,1,2])])['team'][14,1]


def test_fee():
    d=uniform()
    d['hour_k'][12,:,2]=False
    d['c'][12,0]=100.1
    e=[(12,[0,1,2])]
    assert not example(d,'B',e)['team'][13,2]
    d['c'][12,0]=100.101
    assert example(d,'B',e)['team'][13,2]
    d['hour_k'][12,0,1]=False
    d['c'][12,0]=99
    assert example(d,'B',e)['team'][13,2]


def test_diverge():
    d=uniform()
    d['hour_k'][12,:,2]=False
    d['hour_c'][14,8,:2]=[101,99]
    e=[(12,[0,1,2])]
    assert example(d,'F',e)['team'][14,2]
    assert list(example(d,'C',e)['team'][13:16,2])==[False,False,True]


def test_interrupt():
    d=uniform()
    d['hour_k'][12,8,0]=False
    r=example(d,'E',[(12,[0,1,2])])
    assert -1 in r['fills'][9*13:9*14,0] and 1 in r['fills'][9*13:9*14,0]
    assert not r['team'][14,1]
