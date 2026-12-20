import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(192,market(),cuts=(12,28,63))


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
    return compare(192,d,data(d),(r,m),k,lag)


def test_withdrawal():
    d=uniform()
    events=[(12,[0,1,2]),(14,[1,2,3]),(15,[1,2,4])]
    d['c'][13,0]=110
    d['hour_k'][13:17,:,3]=False
    d['hour_k'][14:16,:,4]=False
    d['hour_k'][15,3:5,1]=False
    q={key:example(d,key,events) for key in 'ABCDEF'}
    for key,i in [('A',18),('B',16),('C',17),('F',15)]:
        assert q[key]['reasons'][i,0]==5
        assert q[key]['fills'][i*9,0]==-1
    assert q['E']['team'][-1,0] and q['D']['team'][-1,0]
    d['c'][13,0]=95
    assert not example(d,'E',events)['team'][14,0]
    assert example(d,'D',events)['team'][14,0]


def test_two_kept():
    d=uniform()
    events=[(12,[0,1,2]),(14,[2,3,4])]
    d['c'][13,:2]=110
    d['hour_k'][14:17,:,4]=False
    d['hour_o'][15,:6,0]=np.nan
    for key in 'AC':
        x=example(d,key,events)
        assert np.array_equal(x['team'][15,:5],[False,True,True,True,False])
        assert x['fills'][9*15+6,0]==-1
        assert x['held'].sum(1).max()<=3


def test_stale_competitor():
    d=uniform()
    d['c'][13,0]=114
    d['hour_o'][14,:,3]=np.nan
    events=[(12,[0,1,2]),(14,[1,2,3])]
    for key in 'AC':
        x=example(d,key,events)
        assert x['team'][15,0] and not x['team'][16,0]
    assert example(d,'B',events)['team'][16,0]
