import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(262,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(262,d,data(d),(r,m),k,lag)


ev=[(12,[0]),(14,[0,1,2])]


def wait():
    d=uniform()
    d['hour_k'][:,:,1]=d['k'][:,1]=False
    d['hh'][14:,1]=.1
    return d


def test_unused():
    d=wait()
    assert example(d,'A',ev)['team'][15,3]
    assert example(d,'G',ev)['team'][15,1]
    d['hour_c'][14,:,1]=d['hour_o'][14,:,1]=np.nan
    d['fresh'][14,1]=False
    assert example(d,'A',ev)['team'][15,1]


def test_cycle():
    d=wait()
    d['hour_k'][14,7,1]=True
    assert example(d,'B',ev)['reasons'][15,1]==3
    assert example(d,'I',ev)['reasons'][15,3]==5
    d['hh'][14,3]=.94
    assert example(d,'B',ev)['reasons'][15,3]==5


def test_other_purchase():
    d=wait()
    assert set(np.flatnonzero(example(d,'C',ev)['team'][15]))=={0,2}
    assert example(d,'J',ev)['team'][15,3]
    d['hour_k'][14,:,1]=True
    d['k'][14,1]=True
    assert example(d,'C',ev)['reasons'][15,1]==2
