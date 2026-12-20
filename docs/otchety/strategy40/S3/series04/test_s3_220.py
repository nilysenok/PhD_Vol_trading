import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(220,market(),cuts=(12,28,63))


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
    return compare(220,d,data(d),(r,m),k,lag)


def cycle(d,key):
    d['hour_k'][13,:,:2]=False
    d['hour_k'][13,:,2:5]=False
    d['hour_k'][13,8,2:4]=True
    return example(d,key,[(12,[0,1]),(14,[2,3,4]),(21,[2,3,4])])


def test_days():
    d=uniform()
    a=cycle(d,'A')
    assert a['team'][14,2] and not a['team'][14,3]
    assert a['team'][15,4] and not a['team'][15,3]
    assert a['team'][21,3]
    assert cycle(d,'E')['team'][15,3]


def test_two():
    d=uniform()
    d['c'][14:18,2]=101
    d['fresh'][15,2]=False
    assert cycle(d,'F')['team'][15,3]
    b=cycle(d,'B')
    assert b['team'][18,3] and not b['team'][17,3]
    d['hour_k'][15,:,2]=False
    assert not cycle(d,'B')['team'][16,3]


def test_old_pair():
    d=uniform()
    d['c'][14,:2]=[101,99]
    assert cycle(d,'C')['team'][15,2]
    d['fresh'][13,0]=False
    assert not cycle(d,'C')['team'][15,2]
