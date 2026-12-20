import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(207,market(),cuts=(12,28,63))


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
    return compare(207,d,data(d),(r,m),k,lag)


def path(xs):
    d=uniform()
    d['hour_c'][12,2:,0]=xs
    d['c'][12,0]=xs[-1]
    return d


def granted(d,key):
    return example(d,key,[(12,[0]),(13,[1])])['team'][13,0]


def test_best():
    d=path([101,106,108,109,108,107,107])
    for k in 'ABCE':
        assert granted(d,k)
    assert not granted(d,'F')
    d=path([102,120,115,110,109,108,106])
    for k in 'AC':
        assert not granted(d,k)
    assert granted(d,'B') and granted(d,'E')


def test_first():
    d=path([90,91,92,93,94,95,96])
    assert granted(d,'B')
    assert not granted(d,'A') and not granted(d,'E')
    d=path([110,121,122,123,124,125,126])
    assert not granted(d,'C')
    d['hour_o'][12,3,0]=d['hour_c'][12,3,0]=np.nan
    assert granted(d,'C')


def test_latest():
    d=path([101,102,103,104,105,106,121])
    assert not granted(d,'C')
    d['fresh'][12,0]=False
    assert not any(granted(d,key) for key in 'ABCEF')
    assert granted(d,'D')
