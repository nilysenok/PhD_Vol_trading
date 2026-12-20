import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(257,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(257,d,data(d),(r,m),k,lag)


ev = [(12,[0,1,2])]


def rising():
    d=uniform()
    d['hh'][14:,3]=.97
    d['c'][13:15,3]=[101,103]
    d['c'][14,:2]=98
    d['c'][13,4]=102
    d['c'][14,5]=103
    return d


def test_replacement():
    d=rising()
    for k in 'ABCDEF':
        assert example(d,k,ev)['team'][15,3]
    for k in 'GIJ':
        assert example(d,k,ev)['reasons'][15,3]==4
    d['hour_k'][:,:,2]=d['k'][:,2]=False
    for k in 'GIJ':
        assert example(d,k,ev)['team'][15,3]


def test_exact_median():
    d=rising()
    d['c'][13,:2]=101
    assert not example(d,'A',ev)['team'][15,3]
    assert example(d,'E',ev)['team'][15,3]


def test_unchanged_leader():
    d=rising()
    d['c'][14,4]=110
    assert not example(d,'B',ev)['team'][15,3]
    d['fresh'][13,4]=False
    assert not example(d,'B',ev)['team'][15,3]


def test_no_decline():
    d=rising()
    d['c'][14,0]=100
    assert not example(d,'C',ev)['team'][15,3]
    d['hh'][13,3]=.96
    d["passed"][13,3]=False
    assert not example(d,'F',ev)['team'][15,3]
