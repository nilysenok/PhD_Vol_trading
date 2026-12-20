import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(253,dated(market()),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(253,d,data(d),(r,m),k,lag)


def dated(d):
    d['calendar'] = np.arange(len(d['row']))
    d['calendar'][12:] += 2
    d['calendar'][28:] += 5
    return d


ev = [(12,[1,2,3])]


def test_calendar():
    from calendar253 import days
    import pytest
    np.testing.assert_array_equal(np.diff(days(['2019-01-04','2019-01-07'])),[3])
    with pytest.raises(AssertionError):
        days(['2019-01-04']*2)


def test_return():
    d=dated(uniform())
    d['hour_o'][12,0,0]=99
    assert example(d,'A',ev)['team'][13,0]
    assert not example(d,'G',ev)['team'][13,0]
    d['calendar'][12:]-=1
    assert not example(d,'A',ev)['team'][13,0]
    assert example(d,'D',ev)['team'][13,0]
    d['hour_c'][12,8,0]=99.99
    assert not example(d,'D',ev)['team'][13,0]


def test_opening():
    d=dated(uniform())
    d['hh'][11,0]=.5
    d['hour_o'][12,0,0]=130
    assert not example(d,'B',ev)['team'][13,0]
    d['hour_o'][12,0,0]=105
    assert example(d,'B',ev)['team'][13,0]
    d['hour_o'][12,5,3]=d['hour_c'][12,5,3]=np.nan
    assert not example(d,'B',ev)['team'][13,0]


def test_wait():
    d=dated(uniform())
    d['hh'][11,0]=.5
    d['hour_k'][14,0,0]=False
    q=example(d,'C',ev)
    assert q['reasons'][13,0]==2 and q['reasons'][15,0]==3
    assert not example(d,'C',ev+[(14,[1,2,3])])['team'][15,0]
    d['passed'][13,0]=False
    assert example(d,'C',ev)['reasons'][14,0]==4
