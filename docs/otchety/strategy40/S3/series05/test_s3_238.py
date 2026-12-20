import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(238,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(238,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def path():
    d=uniform()
    d['hh'][:14,12]=.45
    d['hh'][14:17,12]=[.68,.74,.77]
    d['hh'][17:,12]=.89
    d['c'][13:18,12]=[100,106,103,103,105]
    return d


def test_reversal():
    d=path()
    assert example(d,'A',EVENTS)['team'][18,12]
    d['hh'][15,12]=.58
    assert not example(d,'A',EVENTS)['team'][18,12]
    assert example(d,'D',EVENTS)['team'][18,12]
    d['fresh'][14,12]=False
    assert not example(d,'D',EVENTS)['team'][18,12]


def test_jump():
    d=path()
    assert example(d,'E',EVENTS)['team'][18,12]
    assert not example(d,'B',EVENTS)['team'][18,12]
    assert example(d,'I',EVENTS)['team'][18,12]
    d['c'][17,12]=107
    assert example(d,'B',EVENTS)['team'][18,12]


def test_rivals():
    d=path()
    d['hh'][14:,6]=.60
    d['hh'][17:,2]=.80
    assert example(d,'C',EVENTS)['team'][18,12]
    d['hh'][15,6]=.70
    assert not example(d,'C',EVENTS)['team'][18,12]
    assert example(d,'J',EVENTS)['team'][18,12]
    d['hh'][14:17,12]=.45
    assert not example(d,'F',EVENTS)['team'][18,12]


def test_third_tie():
    d=path()
    d['hh'][17,12]=d['hh'][17,2]
    assert not example(d,'A',EVENTS)['team'][18,12]
    d['hh'][17,12]+=1e-10
    assert example(d,'A',EVENTS)['team'][18,12]
