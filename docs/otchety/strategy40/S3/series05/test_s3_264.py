import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(264,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(264,d,data(d),(r,m),k,lag)


ev=[(12,[0,1,2]),(14,[0,1,3])]


def month():
    d=uniform()
    d['month'][:16]=0
    d['month'][16:]=1
    d['hour_k'][:,:,3]=d['k'][:,3]=False
    d['hh'][13,3]=.97
    return d


def test_reenter():
    d=month()
    d['hh'][16:,3]=.98
    for k in 'AG':
        q=example(d,k,ev)
        assert q['reasons'][16,3]==1 and q['reasons'][17,3]==2
    assert not example(d,'D',ev)['team'][17,3]


def test_carry():
    d=month()
    d['hh'][13,3]=.84
    d['hh'][14,3]=.84
    d['hh'][15,2:4]=[.83,.82]
    assert example(d,'J',ev)['reasons'][16,3]==5
    assert example(d,'C',ev)['reasons'][16,3]==1


def test_paid():
    d=month()
    d['hour_k'][14,:,3]=d['k'][14,3]=True
    d['hh'][14,3]=.97
    assert example(d,'J',ev)['reasons'][16,3]==1


def test_dual():
    d=month()
    assert example(d,'B',ev)['reasons'][14,2]==4
    assert example(d,'I',ev)['reasons'][14,2]==0
    d['hh'][15,3]=.97
    q=example(d,'B',ev)
    assert q['team'][16,3] and not q['team'][16,2]
