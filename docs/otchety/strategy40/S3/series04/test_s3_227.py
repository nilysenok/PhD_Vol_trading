import numpy as np
import flow4
from livecheck3 import check,market,compare,data


def test_future():
    check(227,market(),cuts=(12,28,63))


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
    return compare(227,d,data(d),(r,m),k,lag)


EVENTS = [(12,[0,1,2]),(14,[1,2,3]),(18,[2,3,4])]


def test_witness():
    d=uniform()
    d['hour_o'][14,:,0] = 110
    for lag in ((1,1),(2,2)):
        a = example(d,'A',EVENTS,lag)
        assert a['team'][14].sum()==a['team'][18].sum()==2
        assert a['team'][15].sum()==3
        d['hour_o'][14,:,0] = 100
        assert example(d,'A',EVENTS,lag)['team'][15].sum()==2
        d['hour_o'][14,:,0] = 110


def test_drawdown():
    d=uniform()
    d['hour_o'][14,:,0] = 90
    d['c'][15,0] = 88
    b = example(d,'B',EVENTS)
    assert b['team'][14].sum()==b['team'][17].sum()==3
    assert b['team'][15].sum()==b['team'][16].sum()==2
    d['hour_k'][13,8,0] = False
    assert example(d,'B',EVENTS)['team'][15].sum()==3


def test_count():
    d=uniform()
    d['hour_k'][14:16,:,:2] = False
    x = example(d,'C',EVENTS[:1])
    assert x['team'][15].sum()==2 and x['team'][16].sum()==2
    assert x['team'][17].sum()==3
    d['hour_k'][14:16,:,1] = True
    assert example(d,'C',EVENTS[:1])['reasons'][15,0]==0
    assert example(d,'F',EVENTS[:1])['reasons'][15,0]==1
