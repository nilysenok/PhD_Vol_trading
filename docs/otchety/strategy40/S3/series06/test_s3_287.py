import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(287,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(287,d,data(d),(r,m),k,lag)


ev=[(12,[0,1])]


def test_break():
    d=uniform()
    d['hour_k'][13:,3:,1]=False
    d['hour_k'][14:,:,1]=False
    d['k'][13:,1]=False
    d['c'][13:16,0]=[99,99,101]
    assert list(example(d,'A',ev)['reasons'][14:17,0])==[1,2,3]
    assert not example(d,'A',ev+[(13,[0])])['reasons'].any()


def test_both():
    d=uniform()
    d['c'][13,:2]=99
    d['c'][14,1]=99
    r=example(d,'B',ev)['reasons']
    assert list(r[14:16,0])==[1,3] and list(r[14:17,1])==[1,2,3]
    assert not example(d,'B',[(12,[0,1,2])])['reasons'].any()


def test_replacement():
    d=uniform()
    events=ev+[(13,[0,2])]
    assert list(example(d,'C',events)['reasons'][13:15,0])==[1,3]
    d['k'][:15,2]=False
    d['hour_k'][:15,:,2]=False
    assert list(example(d,'C',events)['reasons'][13:17,0])==[1,2,0,3]
    d['hour_o'][12,2,1]=d['hour_c'][12,2,1]=np.nan
    assert not example(d,'C',events)['reasons'].any()
