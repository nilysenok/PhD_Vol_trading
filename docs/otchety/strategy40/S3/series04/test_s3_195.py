import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(195,market(),cuts=(12,28,63))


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
    return compare(195,d,data(d),(r,m),k,lag)


def test_partial():
    d=uniform()
    events=[(12,[0]),(13,[1])]
    d['hour_c'][12,8,0]=110
    for key in 'ABCF':
        assert not example(d,key,events)['team'][13,0]
    assert example(d,'E',events)['team'][13,0]


def test_breaks_and_tie():
    d=uniform()
    events=[(12,[0]),(17,[1])]
    for k,x in enumerate((100,104,101,104,102,100,99),13):
        d['hour_c'][k,:,0]=x
    d['hour_c'][14,0,0]=99
    d['hour_c'][16,0,0]=103
    for k,end in zip('ABC',(18,20,19)):
        x=example(d,k,events)
        assert x['team'][end-1,0] and x['reasons'][end,0]==5


def test_recovery_absent():
    d=uniform()
    events=[(12,[0]),(17,[1])]
    d['hour_c'][13:17,8,0]=[100,106,108,109]
    d['hour_c'][13,4,0]=110
    for key in 'BC':
        assert not example(d,key,events)['team'][17,0]
    d['hour_c'][16,8,0]=np.nan
    assert not example(d,'A',events)['team'][17,0]
