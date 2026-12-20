import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(263,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(263,d,data(d),(r,m),k,lag)


ev=[(12,[3,4]),(14,[0,1,2])]


def test_cross():
    d=uniform()
    d['hh'][12,0]=.2
    assert example(d,'A',ev)['team'][14].sum()==1
    assert example(d,'A',ev)['team'][15].sum()==3
    d['k'][:,0]=d['hour_k'][:,:,0]=False
    assert example(d,'A',ev)['team'][15].sum()==1
    d['hh'][12,0]=.9
    assert example(d,'A',ev)['team'][14].sum()==3


def test_one_exit():
    d=uniform()
    d['k'][:,3]=d['hour_k'][:,:,3]=False
    assert set(np.flatnonzero(example(d,'B',ev)['team'][15]))=={0,1}
    assert example(d,'I',ev)['team'][15].sum()==3
    d['k'][:,3]=d['hour_k'][:,:,3]=True
    assert example(d,'B',ev)['team'][15].sum()==3


def test_levels():
    d=uniform()
    d['c'][11:14,0]=[95,96,98]
    d['c'][11,2]=103
    d['c'][15,2]=103
    a=example(d,'C',ev)
    assert a['team'][15,1] and not a['team'][15,2] and a['team'][16,2]
    assert example(d,'J',ev)['team'][15,2]
    d['fresh'][11,2]=False
    assert not example(d,'C',ev)['team'][16,2]
