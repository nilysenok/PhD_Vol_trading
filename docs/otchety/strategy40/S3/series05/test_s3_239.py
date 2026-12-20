import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(239,market(),keys="ABCDEFGIJ",cuts=(12,28,63,131))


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
    return compare(239,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1])]


def race(starts=(14,16),rank=(13,15)):
    d=uniform()
    for j,k,l in zip([3,4],starts,rank):
        d['hour_k'][:k,:,j]=d['k'][:k,j]=False
        d['hh'][l:,j]=.99 if j==3 else .98
    return d


def test_challenge():
    d=race()
    assert example(d,'A',EVENTS)['team'][17,3]
    assert example(d,'G',EVENTS)['team'][17,4]
    assert not example(d,'A',[(12,[0,1,2])])['team'][17,3]
    d['fresh'][12,3]=False
    assert not example(d,'G',EVENTS)['team'][17,4]


def test_distance():
    d=race((16,15))
    assert example(d,'C',EVENTS)['team'][17,4]
    assert example(d,'J',EVENTS)['team'][17,3]
    d=race((13,15))
    assert example(d,'C',EVENTS)['team'][16,3]
    assert not example(d,'A',EVENTS)['team'][16,3]
    d['hour_k'][17,5,3]=False
    assert not example(d,'A',EVENTS)['team'][18,3]


def test_young():
    d=race((126,127),(128,129))
    d['c'][129,3]=101
    assert example(d,'B',EVENTS)['team'][130,3]
    assert example(d,'I',EVENTS)['team'][130,4]
    d['hour_k'][:,:,2]=False
    d['k'][:,2]=False
    assert example(d,'B',[(12,[0,1,2])])['team'][130,3]
