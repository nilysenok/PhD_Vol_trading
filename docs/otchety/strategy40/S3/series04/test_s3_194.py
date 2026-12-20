import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(194,market(),cuts=(12,28,63))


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
    return compare(194,d,data(d),(r,m),k,lag)


def test_empty_right_and_booking():
    events=[(12,[0,1,2]),(14,[1,2,3])]
    d=uniform()
    d['hour_k'][11:16,:,1]=False
    d['hour_o'][17,0:4,0]=np.nan
    a,b,e=(example(d,k,events) for k in 'ABE')
    assert e['reasons'][15,0]==5
    for x in a,b:
        assert x['fills'][16*9+2,1]==1
        assert x['reasons'][17,0]==5 and x['fills'][17*9+4,0]==-1
        assert x['held'].sum(1).max()<=3


def test_two_different():
    d=uniform()
    events=[(12,[0,1,2]),(14,[2,3,4])]
    d['hour_k'][14,2:4,3]=False
    d['hour_k'][15,0:4,3]=False
    d['hour_k'][15,0:2,2]=False
    d['hour_k'][16,:6,4]=False
    c,f=(example(d,k,events) for k in 'CF')
    assert (c['reasons'][17,:2]==5).all()
    assert (f['reasons'][16,:2]==5).all()


def test_no_idle():
    d=uniform()
    events=[(12,[0,1,2]),(14,[1,2,3])]
    assert example(d,'B',events)['team'][-1,0]
    assert not example(d,'A',events)['team'][15,0]
