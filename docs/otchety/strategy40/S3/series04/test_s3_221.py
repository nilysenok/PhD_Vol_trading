import numpy as np
from halfCheck4 import check,uniform,example,LAGS


def test_future():
    check(221)


EVENTS = [(12,[0]),(15,[1])]


def test_share_and_release():
    for lag in LAGS:
        d = uniform()
        d['c'][16:,0] = 98
        d['hour_k'][22:,:,0] = False
        a = example(221,d,'A',EVENTS,lag)
        u = 15*9+lag[1]-1
        assert a['weight'][u,0]==a['weight'][16*9+lag[0]+1,1]==.5
        assert a['weight'][20*9,0]==.5 and a['weight'][23*9,0]==0
        assert abs(a['rebalance']).sum()==2.5
        c = example(221,d,'C',EVENTS,lag)
        assert c['weight'][u,0]==.5 and c['weight'][u+18,0]==0
        assert abs(c['rebalance']).sum()==3


def test_reversal():
    for lag in LAGS:
        d = uniform()
        d['hour_k'][16,:5,1] = False
        b = example(221,d,'B',EVENTS,lag)
        assert b['weight'][15*9+5,1]==.5 and b['weight'][18*9,1]==1
        assert not b['topups'].any()


def test_no_execution():
    d = uniform()
    d['hour_o'][15,0,0] = d['hour_c'][15,0,0] = np.nan
    a = example(221,d,'A',EVENTS)
    assert a['weight'][15*9,0]==1 and a['weight'][16*9+2,1]==1
    b = example(221,uniform(),'A',[(12,[0,1,2]),(15,[3])])
    assert not b['reductions'].any()
