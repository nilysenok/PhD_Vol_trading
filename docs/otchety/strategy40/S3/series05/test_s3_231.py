import numpy as np
import flow5
from livecheck3 import check,market,compare,data


def test_future():
    check(231,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(231,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(18,[0,1,2])]


def swap(k,x,y):
    d=uniform()
    d['hh'][:,4:] = .3
    d['hh'][:14,:4] = [.98,.90,.80,.70]
    d['hh'][14:,:4] = [.98,.90,y,x]
    return example(d,k,EVENTS)


def test_separated():
    assert swap('A',.81,.80)['team'][15,3]
    assert swap('B',.69,.67)['team'][15,3]
    assert swap('C',.76,.74)['team'][15,3]
    assert not swap('A',.76,.74)['team'][15,3]
    assert not swap('B',.76,.74)['team'][15,3]
    assert not swap('F',.81,.80)['team'][15,3]


def test_old_leader():
    d=uniform()
    d['hh'][:,4:] = .3
    d['hh'][:14,:4] = [.98,.90,.80,.70]
    d['hh'][14:,:4] = [.60,.90,.80,.83]
    assert example(d,'A',EVENTS)['team'][15,3]
    assert not example(d,'G',EVENTS)['team'][15,3]
    assert not example(d,'B',EVENTS)['team'][15,3]
    assert example(d,'I',EVENTS)['team'][15,3]


def test_tie():
    assert not swap('A',.80,.70)['team'][15,3]
    assert swap('J',.81,.60)['team'][15,3]
    assert not swap('C',.81,.60)['team'][15,3]
