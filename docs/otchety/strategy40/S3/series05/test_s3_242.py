import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(242,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(242,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def test_level():
    d=uniform()
    d['hour_c'][12,0,0]=105
    d['hour_c'][12,1,0]=95
    d['hour_c'][12,2:,0]=d['hour_o'][12,2:,0]=np.nan
    d['c'][14,0]=105
    for lag in ((1,1),(2,2)):
        a=example(d,'A',EVENTS,lag)
        assert not a['team'][13:15,0].any()
        assert a['team'][15,0] and a['expired'][108+lag[0]+1,0]
        assert not example(d,'G',EVENTS,lag)['team'][15,0]


def test_later_buy():
    d=uniform()
    d['hour_c'][12,2,0]=d['hour_o'][12,2,0]=np.nan
    a=example(d,'A',EVENTS)
    assert a['expired'][9*12+2,0] and a['fills'][9*12+3,0]==1
    assert a['team'][13,0]


def test_unpaid():
    d=uniform()
    d['hh'][14:,3]=.99
    assert not example(d,'B',EVENTS)['team'][15,3]
    assert example(d,'E',EVENTS)['team'][15,3]
    d['hour_k'][:15,:,2]=False
    assert example(d,'B',EVENTS)['team'][15,3]
    assert example(d,'I',EVENTS)['team'][15].sum()==2


def test_return():
    d=uniform()
    d['hour_k'][14,:,3]=False
    e=EVENTS+[(14,[1,2,3])]
    c=example(d,'C',e)
    assert c['fills'][9*14,0]==-1 and c['fills'][9*15+2,0]==1
    d['hour_k'][14,3,0]=False
    assert not example(d,'C',e)['team'][15,0]
    assert example(d,'J',e)['team'][15,0]


def test_reissued():
    d=uniform()
    d['hour_k'][:20]=False
    d['hh'][14:,3]=.99
    d['hh'][15:,1]=.19
    d['hh'][16:,4]=.98
    b=example(d,'B',EVENTS)
    assert not b['team'][15,2] and b['team'][16,2]
    assert b['team'][17,2] and not b['team'][17,4]
