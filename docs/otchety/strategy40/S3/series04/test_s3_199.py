import numpy as np
import flow4
from choice4 import check,compare
from livecheck3 import market,data


def test_future():
    check(199,market(),cuts=(12,28,63))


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
    return compare(199,d,data(d),(r,m),k,lag)


def test_extra():
    events=[(12,[0]),(14,[1]),(18,[1])]
    d=uniform()
    d['hour_c'][14,8,0]=110
    d['hh'][13,0]=0.1
    for k in 'ABCEF':
        x=example(d,k,events)
        assert x['reasons'][15,0]==3
        assert x['fills'][9*15+2,0]==1
        assert x['fills'][9*18,0]==-1
    assert example(d,'D',events)['team'][18,0]


def test_busy_and_postponed():
    d=uniform()
    events=[(12,[0,1,2]),(14,[1,2,3])]
    d['hour_c'][14,8,0]=107
    assert example(d,'A',events)['reasons'][15,0]==2
    d['hour_k'][13:17,:,3]=False
    a=example(d,'A',events)
    assert a['fills'][9*15+2,0]==1 and a['fills'][9*18,0]==-1
    assert example(d,'C',events)['reasons'][15,0]==0


def test_pending():
    d=uniform()
    d['hour_c'][14:16,8,0]=[103,105]
    d['hour_o'][14,:,0]=np.nan
    d['hour_c'][14,:,0]=np.nan
    events=[(12,[0]),(14,[1])]
    a=example(d,'A',events)
    assert a['fills'][15*9,0]==-1 and a['reasons'][16,0]==3
    assert not a['team'][15,0]
