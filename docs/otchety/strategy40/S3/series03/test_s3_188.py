import numpy as np
from livecheck3 import check,market,compare,data


def test_future():
    check(188,market(),cuts=(12,28,63))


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
    return compare(188,d,data(d),(r,m),k,lag)


def test_agreement():
    d=uniform()
    e=[(12,[0]),(16,[1])]
    d['hh'][15,1]=1
    d['c'][15,1]=120
    assert example(d,'A',e)['team'][17,0]
    d['hh'][16,1]=1
    d['c'][16,1]=121
    assert example(d,'A',e)['team'][17,1]


def test_pending():
    d=uniform()
    e=[(12,[0]),(16,[1]),(17,[2])]
    assert example(d,'B',e)['team'][17,2]
    d['hour_c'][16,:,1]=d['hour_o'][16,:,1]=np.nan
    assert not example(d,'B',e)['team'][17].any()
    d['hour_k'][16,:,1]=False
    d['hour_o'][16,:,1]=d['hour_c'][16,:,1]=90
    assert example(d,'B',e)['team'][17,2]


def test_late():
    d=uniform()
    d['c'][16:19,1]=[105,109,110]
    e=[(12,[0]),(16,[1])]
    c=example(d,'C',e)
    assert c['team'][18,1] and not c['team'][17,1]
    d['hour_c'][16,:,0]=d['hour_o'][16,:,0]=np.nan
    c=example(d,'C',e)
    assert c['team'][19,1] and not c['team'][18,1]
