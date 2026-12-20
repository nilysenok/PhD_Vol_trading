import numpy as np
from gate4 import check,market,compare,data


def test_future():
    check(208,market(),cuts=(12,28,63))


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
    return compare(208,d,data(d),(r,m),k,lag)


def turn(d,k,e=None):
    if e is None:
        e=[(12,[0]),(13,[1])]
    return example(d,k,e)['team'][:,0]


def test_extremes():
    d=uniform()
    d['hour_c'][13,:,0]=[100,110,110,99,110,100,103,103,101]
    assert not turn(d,'A')[14] and turn(d,'E')[14]
    d['hour_c'][13,3,0]=d['hour_o'][13,3,0]=np.nan
    d['hour_c'][14,:,0]=[103,102,101,100,99,99,99,99,99]
    assert turn(d,'A')[14] and not turn(d,'A')[15]
    d['hour_c'][13,3,0]=d['hour_o'][13,3,0]=110
    assert turn(d,'A')[15]


def test_cross():
    d=uniform()
    d['hour_c'][13,:,0]=[105,106,105,104,106,108,109,109,110]
    assert not turn(d,'B')[14] and turn(d,'F')[14]
    d['hour_c'][12,8,0]=102
    assert turn(d,'B')[14]


def test_credit():
    d=uniform()
    d['hour_c'][13,:,0]=[90,90,90,90,91,92,91,91,91]
    assert turn(d,'C')[14]
    for v in (90,88):
        d['hour_c'][13,7,0]=v
        assert not turn(d,'C')[14]
    d['hour_c'][13,:,0]=120
    d['hour_c'][14,:,0]=130
    d['hour_c'][15,:,0]=115
    assert turn(d,'C',[(12,[0]),(13,[1]),(14,[0]),(15,[1])])[16]
