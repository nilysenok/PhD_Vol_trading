import numpy as np
from halfCheck4 import check,uniform,example,LAGS


def test_future():
    check(225)


EVENTS = [(12,[0,1]),(14,[1,2]),(18,[0,1])]


def test_extension():
    for lag in LAGS:
        d = uniform()
        d['c'][13,0] = 101
        d['hour_k'][15,:,1] = False
        for k in 'ACD':
            x = example(225,d,k,EVENTS,lag)
            assert x['weight'][14*9+lag[1]-1,0]==(.5 if k=='A' else 1)
            assert x['weight'][17*9,1]==(.5 if k=='C' else 1)


def test_return():
    for lag in LAGS:
        d = uniform()
        d['hh'][14:20,0] = .4
        x = example(225,d,'B',EVENTS,lag)
        assert not x['team'][18:21,0].any()
        assert x['weight'][21*9+lag[0]+1,0]==.5
        f = example(225,d,'F',EVENTS,lag)
        assert not f['team'][18:,0].any()


def test_no_replacement():
    d = uniform()
    d['hour_k'][14:,:,2] = False
    x = example(225,d,'B',EVENTS)
    assert x['weight'][19*9,0]==1
    d = uniform()
    d['hh'][14,0] = .35
    x = example(225,d,'B',EVENTS)
    assert x['weight'][19*9,0]==.5


def test_second_extension():
    d = uniform()
    d['hour_o'][14,0,0] = d['hour_c'][14,0,0] = np.nan
    d['c'][13:,0] = 104
    x = example(225,d,'A',EVENTS+[(21,[1,2])])
    assert x['weight'][21*9,0]==1 and x['reductions'].sum()==1
