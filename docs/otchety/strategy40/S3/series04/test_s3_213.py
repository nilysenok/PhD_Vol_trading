import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(213,market(),cuts=(12,28,63))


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
    return compare(213,d,data(d),(r,m),k,lag)


def grant(d,k):
    return example(d,k,[(12,[0,1])])['team'][:,1]


def test_ratio():
    d=uniform()
    d['c'][13:15,:2]=[[110,105],[104,104]]
    assert grant(d,'A')[15]
    assert not grant(d,'B')[15]
    d['fresh'][13,1]=False
    assert not grant(d,'A')[15] and grant(d,'F')[15]


def test_again():
    d=uniform()
    d['c'][13:16,:2]=[[115,110],[110,100],[109,101]]
    assert grant(d,'B')[16] and not grant(d,'A')[16]
    assert not grant(d,'B')[15]


def test_days():
    d=uniform()
    d['c'][13:16,:2]=[[120,100],[119,101],[119,102]]
    assert not grant(d,'C')[15] and grant(d,'C')[16]
    d['c'][15,1]=119
    assert not grant(d,'C')[16]
    d['c'][15,1]=102
    r=example(d,'C',[(12,[0,1]),(16,[0,1,2])],(2,2))
    assert r['team'][16,1] and r['held'].sum(1).max()<=2
