import numpy as np
import flow6
from livecheck3 import market,data
from driver6 import check,compare


def test_future():
    check(283,market(),keys="ABCDEFGIJ",cuts=(12,28,63))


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
    return compare(283,d,data(d),(r,m),k,lag)


ev=[(12,[3])]


def fall():
    d=uniform()
    d['c'][0,3]=130
    d['c'][126,3]=99
    d['hh'][125:127,3]=[100/130,.99]
    return d


def test_decay():
    d=fall()
    d['c'][127:129,3]=[130,131]
    assert list(example(d,'A',ev)['reasons'][127:130,3])==[1,2,3]
    d['c'][1,3]=130
    assert not example(d,'A',ev)['reasons'].any()


def test_hold_rank():
    d=fall()
    d['c'][126:129,3]=[80,105,107]
    d['hh'][126,3]=.8
    assert list(example(d,'B',ev)['reasons'][127:130,3])==[1,2,3]
    d['fresh'][2,3]=False
    assert not example(d,'B',ev)['reasons'].any()


def test_false_rank():
    d=fall()
    d['hh'][127,3]=.98
    d['c'][130,3]=101
    assert list(example(d,'C',ev)['reasons'][129:132,3])==[1,2,3]
    d['fresh'][127,3]=False
    assert not example(d,'C',ev)['reasons'].any()
