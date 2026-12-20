import numpy as np
import flow5
from livecheck3 import market,data
from queue5 import check,compare


def test_future():
    check(250,funded(market()),keys="ABCDEFGIJ",cuts=(12,28,63,91))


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
    return compare(250,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2])]


def funded(d):
    d['rf'] = np.arange(len(d['row']))*.0001
    return populate(d)


def populate(d):
    d['passed'][:]=False
    c,r = d['c'],d['rf']
    for j in range(17):
        idx = np.flatnonzero(d['fresh'][:,j])
        for u,v in zip(idx,idx[63:]):
            d['passed'][v,j]=c[v,j]/c[u,j]-1>np.expm1(r[v]-r[u])
    return d


def cross():
    d=funded(uniform())
    d['hh'][80:,3]=.99
    d['c'][80:83,3]=[101,102,103]
    d['rf'][80:]-=.00005
    d['rf'][82:]+=.00002
    return populate(d)


def test_confirm():
    from rf250 import confirm
    import pytest
    d=cross()
    d['fresh'][17,3]=False
    populate(d)
    args = d['c'],d['fresh'],d['rf'],d['passed']
    assert confirm(*args)==d['fresh'].sum()
    d['passed'][80,3]=False
    with pytest.raises(AssertionError):
        confirm(*args)


def test_edge():
    d=cross()
    assert not example(d,'A',EVENTS)['team'][81,3]
    assert example(d,'G',EVENTS)['team'][81,3]
    d['hour_k'][80,2,3]=False
    assert example(d,'A',EVENTS)['team'][81,3]
    d['fresh'][79,3]=False
    assert not example(populate(d),'A',EVENTS)['team'][81,3]


def test_wait():
    d=cross()
    assert example(d,'B',EVENTS)['team'][81:84,3].tolist()==[False,False,True]
    assert example(d,'I',EVENTS)['team'][82,3]
    d['rf'][81:]=np.nan
    d={k:v[:82].copy() for k,v in d.items()}
    assert example(d,'B',EVENTS)['reasons'][81,3]==1


def test_rate_only():
    d=cross()
    d['c'][80,3]=100.63
    populate(d)
    assert example(d,'J',EVENTS)['team'][81,3]
    assert not example(d,'C',EVENTS)['team'][81,3]
    d['c'][80,3]=101
    assert example(populate(d),'C',EVENTS)['team'][81,3]


def test_just_rate():
    d=cross()
    d['c'][79:81,3]=100.63
    populate(d)
    assert example(d,'E',EVENTS)['team'][81,3]
    assert not example(d,'J',EVENTS)['team'][81,3]
    d=cross()
    d['hh'][81,3]=.1
    assert not example(d,'B',EVENTS)['team'][83,3]
