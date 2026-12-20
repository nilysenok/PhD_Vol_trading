import numpy as np
from halfCheck4 import check,uniform,example,LAGS


def test_future():
    check(224)


EVENTS = [(12,[0,1,2]),(14,[0,1,3]),(15,[0,1,2]),(18,[0,2,4]),(21,[0,1,2])]


def test_two_neighbours():
    for lag in LAGS:
        x = example(224,uniform(),'A',EVENTS,lag)
        q = x['rebalance']
        assert q[14*9+lag[1]-1,0]==q[18*9+lag[1]-1,0]==-.5
        assert not x['team'][18:21,0].any()
        assert x['weight'][21*9+4,0]==1
        d = example(224,uniform(),'D',EVENTS,lag)
        assert not d['team'][14,0] and d['team'][15,0]


def test_marks():
    for lag in LAGS:
        d = uniform()
        d['c'][13:16,:2] = 90
        d['hh'][13:,1] = .99
        d['c'][12,0] = 120
        d['c'][17:,0] = 120
        for key,j,t in [('B',0,17),('C',0,18),('F',0,None)]:
            x = example(224,d,key,EVENTS,lag)
            assert x['rebalance'][14*9+lag[1]-1,j]==-.5
            if t:
                assert x['rebalance'][t*9+lag[0]-1,j]==.5
            else:
                assert x['weight'][-1,j]==.5


def test_both_left():
    x = example(224,uniform(),'A',[(12,[0,1,2]),(15,[0,3,4])])
    assert x['rebalance'][15*9,0]==-1 and not x['reductions'].any()


def test_absent():
    d = uniform()
    d['hour_o'][14,0,0] = d['hour_c'][14,0,0] = np.nan
    d['hh'][13:,1] = .99
    x = example(224,d,'C',EVENTS)
    assert x['weight'][-1,0]==1 and not x['topups'].any()
