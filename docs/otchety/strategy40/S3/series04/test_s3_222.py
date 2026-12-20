import numpy as np
from halfCheck4 import check,uniform,example,LAGS


def test_future():
    check(222)


EVENTS = [(12,[0,1]),(17,[0])]


def fall():
    d = uniform()
    d['c'][12:18,0] = [107,97,96,98,105,107]
    d['c'][18:,0] = 108
    d['hour_o'][14,:,0] = 98
    return d


def test_three_triggers():
    for lag in LAGS:
        for key,t in zip('ABCDF',[16,19,18,None,15]):
            x = example(222,fall(),key,EVENTS,lag)
            u = 14*9+lag[1]-1
            assert x['rebalance'][u,0]==-.5
            if t:
                assert x['rebalance'][t*9+lag[0]-1,0]==.5
                assert abs(x['rebalance']).sum()==4
            else:
                assert x['weight'][-1,0]==.5 and abs(x['rebalance']).sum()==3.5


def test_skip_trade():
    d = fall()
    d['hour_o'][14,0,0] = d['hour_c'][14,0,0] = np.nan
    x = example(222,d,'A',EVENTS)
    assert x['weight'][-1,0]==1 and not x['topups'].any()
    d = fall()
    d['hour_o'][16,0,0] = d['hour_c'][16,0,0] = np.nan
    x = example(222,d,'A',EVENTS)
    assert x['weight'][-1,0]==.5 and x['topups'].sum()==1


def test_coincident_sale():
    x = example(222,fall(),'C',[(12,[0,1]),(14,[0])])
    assert x['weight'][15*9,0]==1 and x['rebalance'][15*9,0]==.5
    x = example(222,fall(),'A',[(12,[0,1]),(16,[1])])
    assert x['rebalance'][16*9,0]==-.5 and not x['topups'].any()
