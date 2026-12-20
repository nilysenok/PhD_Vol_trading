import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(212,market(),cuts=(12,28,63))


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
    return compare(212,d,data(d),(r,m),k,lag)


def grant(d,key):
    return example(d,key,[(12,[0,1,2])])['team'][:,2]


def test_best():
    d=uniform()
    d['c'][13,:3]=[99,100,103]
    assert grant(d,'A')[14]
    d['c'][13,1]=101
    assert not grant(d,'A')[14]
    d['fresh'][13,1]=False
    assert not grant(d,'F')[14]


def test_after():
    d=uniform()
    d['c'][13:15,:3]=[[90,90,80],[91,91,85]]
    assert grant(d,'B')[15] and not grant(d,'F')[15]
    d['c'][14,:3]=[99,99,85]
    assert not grant(d,'B')[15]


def test_debt():
    d=uniform()
    d['c'][13:17,:3]=[[99,99,90],[100,100,98],[99,99,88],[100,100,99]]
    assert not grant(d,'C')[17]
    d['c'][16,2]=110
    assert grant(d,'C')[17]
    d['fresh'][13,2]=False
    assert not grant(d,'C')[17]
