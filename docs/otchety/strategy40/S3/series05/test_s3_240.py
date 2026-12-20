import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(240,market(),keys="ABCDEFGIJ",cuts=(12,28,63,131))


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
    return compare(240,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def bars():
    d=uniform()
    d['hh'][129:,3]=1
    d['k'][:129,3]=d['hour_k'][:129,:,3]=False
    d['hour_c'][129,:,3]=102
    return d


def test_last():
    d=bars()
    assert example(d,'A',EVENTS)['team'][130,3]
    assert not example(d,'G',EVENTS)['team'][130,3]
    d['hour_k'][129,7,3]=False
    assert not example(d,'A',EVENTS)['team'][130,3]
    assert example(d,'D',EVENTS)['team'][130,3]


def test_delayed():
    d=bars()
    d['hour_c'][129,0,3]=d['hour_o'][129,0,3]=np.nan
    d['hour_k'][129,0,3]=False
    d['hour_o'][129,1,3]=101
    d['c'][12,3]=104
    d['hour_c'][129,3,3]=105
    assert example(d,'B',EVENTS)['team'][130,3]
    d['hour_c'][129,1,3]=105
    assert not example(d,'B',EVENTS)['team'][130,3]
    assert example(d,'I',EVENTS)['team'][130,3]


def test_back():
    d=bars()
    d['hour_c'][129,8,3]=100
    assert not example(d,'C',EVENTS)['team'][130,3]
    assert example(d,'J',EVENTS)['team'][130,3]
    d['hour_c'][129,5,3]=99
    assert example(d,'C',EVENTS)['team'][130,3]
    d['hour_k'][129,6,3]=False
    assert not example(d,'C',EVENTS)['team'][130,3]
    assert example(d,'F',EVENTS)['team'][130,3]
