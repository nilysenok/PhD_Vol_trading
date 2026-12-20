import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(241,market(),keys="ABCDEFGIJ",cuts=(12,28,63,131))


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
    return compare(241,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(127,[0,1,2])]


def early():
    d=uniform()
    d['hour_o'][:120]=120
    d['hour_o'][127:,0,3]=130
    return d


def test_pair():
    d=early()
    d['hh'][127:,3]=.99
    assert not example(d,'A',EVENTS)['team'][128,3]
    assert example(d,'G',EVENTS)['team'][128,3]
    assert example(d,'A',EVENTS)['team'][129,3]
    assert not example(d,'A',EVENTS+[(129,[0,1,2])])['team'][130,3]


def test_prices():
    d=early()
    d['hour_o'][128,0,0]=d['hour_c'][128,0,0]=np.nan
    d['hour_o'][128,1,0]=115
    assert not example(d,'B',EVENTS)['team'][128].any()
    assert example(d,'B',EVENTS)['team'][129,0]
    assert not example(d,'I',EVENTS)['team'][129,0]
    d['passed'][127,0]=False
    assert example(d,'B',EVENTS)['team'][129,0]


def test_hold():
    d=early()
    d['hh'][127,3]=.99
    d['hour_o'][129:,0,3]=100
    c=example(d,'C',EVENTS)
    assert c['team'][129:131,3].all()
    assert not example(d,'J',EVENTS)['team'][130,3]
    d['passed'][129,3]=False
    assert not example(d,'C',EVENTS)['team'][130,3]


def test_warm():
    d=early()
    d['hour_o'][120:,0,3]=130
    assert not example(d,'D',EVENTS)['team'][125].any()
    assert example(d,'D',EVENTS)['team'][126,3]
    d['fresh'][0,3]=False
    assert not example(d,'D',EVENTS)['team'][126,3]
