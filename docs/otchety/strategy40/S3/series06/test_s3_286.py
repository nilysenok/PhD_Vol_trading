import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(286,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(286,d,data(d),(r,m),k,lag)


ev=[(12,[0,1]),(13,[0,1,2])]


def test_common_hour():
    d=uniform()
    d['c'][13:15,0]=[99,101]
    assert list(example(d,'A',ev)['reasons'][14:16,0])==[1,3]
    d['hour_o'][13,2,1]=d['hour_c'][13,2,1]=np.nan
    assert not example(d,'A',ev)['reasons'][14,0]
    assert example(d,'A',ev,(2,1))['reasons'][14,0]==1


def test_two():
    d=uniform()
    d['c'][13:15,:2]=[[99,101],[101,102]]
    assert list(example(d,'B',ev[:1])['reasons'][14:16,0])==[1,3]
    assert not example(d,'B',ev)['reasons'][14,0]


def test_last():
    d=uniform()
    d['c'][13,:3]=[101,101,99]
    d['c'][16,2]=101
    assert list(example(d,'C',ev)['reasons'][14:18,2])==[1,2,0,3]
    assert not example(d,'C',[(12,[0,1,2])])['reasons'].any()
    assert not example(d,'C',ev+[(15,[1,2]),(16,[0,1,2])])['reasons'][17,2]
