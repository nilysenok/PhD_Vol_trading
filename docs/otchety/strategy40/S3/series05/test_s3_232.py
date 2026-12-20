import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(232,market(),keys="ABCDEFGIJ",cuts=(12,28,63,131))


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
    return compare(232,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def record(recent):
    d=uniform()
    c=d['c'][:,3]
    c[:]=80.
    c[4]=120.
    c[7]=100.
    c[129]=85.
    c[130:130+len(recent)]=recent
    d['hh'][:,3]=-np.inf
    for t in range(125,len(c)):
        d['hh'][t,3]=c[t]/max(c[t-125:t+1])
    return d


def test_recovery():
    d=record([84,84,86])
    assert example(d,'E',EVENTS)['team'][131,3]
    assert example(d,'I',EVENTS)['team'][132,3]
    b=example(d,'B',EVENTS)
    assert b['reasons'][131:134,3].tolist()==[4,3,2]
    assert not example(d,'A',EVENTS)['team'][131,3]
    d['passed'][131,3]=False
    assert not example(d,'B',EVENTS)['team'][133,3]


def test_standing_and_expiring():
    d=record([83,86,87])
    assert example(d,'A',EVENTS)['team'][132,3]
    d=record([88])
    assert not example(d,'A',EVENTS)['team'][131,3]
    assert example(d,'G',EVENTS)['team'][131,3]
    d=record([102])
    assert example(d,'A',EVENTS)['team'][132,3]==False


def test_first():
    d=record([123])
    assert example(d,'C',EVENTS)['team'][131,3]
    d['hh'][126,3]=.99
    assert not example(d,'C',EVENTS)['team'][131,3]
    assert example(d,'J',EVENTS)['team'][131,3]
    d['fresh'][:5,3]=False
    assert not example(d,'F',EVENTS)['team'][131,3]


def test_tied_peak():
    d=record([110])
    d['c'][7,3]=120.
    d['hh'][130,3]=110/120
    assert example(d,'A',EVENTS)['team'][131,3]
    assert not example(d,'E',EVENTS)['team'][131,3]
