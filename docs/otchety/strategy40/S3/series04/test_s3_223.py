import numpy as np
from halfCheck4 import check,uniform,example,LAGS


def test_future():
    check(223)


EVENTS = [(12,[0,1]),(14,[1]),(16,[0,1]),(18,[0])]


def reset():
    d = uniform()
    d['hour_o'][14,:,0] = 90
    d['c'][16:20,0] = [101,110,120,125]
    return d


def test_repeated():
    for lag in LAGS:
        for key,day in zip('ABC',[17,19,20]):
            r = example(223,reset(),key,EVENTS,lag)
            assert r['weight'][16*9+4,0]==.5
            assert r['rebalance'][9*day+lag[0]-1,0]==.5
            assert abs(r['rebalance']).sum()==5


def test_new_debt():
    d = reset()
    d['hour_o'][20,:,0] = 95
    d['c'][22:25,0] = [104,105,106]
    r = example(223,d,'C',EVENTS+[(20,[]),(22,[0])])
    assert r['weight'][23*9,0]==.5
    assert r['weight'][25*9,0]==1
    d['hour_o'][20,0,0] = np.nan
    d['hour_c'][20,0,0] = np.nan
    r = example(223,d,'C',EVENTS+[(20,[]),(22,[0])])
    assert r['weight'][25*9,0]==1


def test_skip():
    d = reset()
    d['hour_k'][19,2:4,0] = False
    r = example(223,d,'F',EVENTS)
    assert not r['team'][16:20,0].any()
    assert r['team'][20,0] and r['weight'][21*9,0]==1


def test_full_turn():
    d = reset()
    d['hour_o'][20,:,0] = 110
    d['hour_o'][21,:,0] = 95
    d['c'][23:26,0] = [115,120,125]
    for lag in LAGS:
        r = example(223,d,'C',EVENTS+[(21,[]),(23,[0])],lag)
        assert r['weight'][20*9+2,0]==1
        assert r['weight'][25*9+2,0]==.5 and r['weight'][26*9+2,0]==1
        assert np.isclose(abs(r['rebalance']).sum(),7)
