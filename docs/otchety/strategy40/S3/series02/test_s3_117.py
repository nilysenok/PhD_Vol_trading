import numpy as np
from types import SimpleNamespace


def test_vacancy():
    from reserve117 import check
    prices = np.ones((12,17))
    seat = np.zeros_like(prices,bool)
    seat[:,:2] = True
    seat[:6,2] = True
    prices[5,0] = 2.
    f = SimpleNamespace(ds=np.arange(12),reset=np.arange(12)%6==0,row=np.ones(12,bool),
                        fresh=prices>0,passed=prices>0,hh=prices,seat=seat,close=prices)
    right = np.repeat(seat,9,axis=0)
    trend = np.ones_like(right)
    trend[:55,5] = False
    g = dict(k=trend,o=np.ones_like(right,float),right=right,month=np.arange(108)//54)
    a = check(f,g)
    assert a['A'][63,5] and not a['A'][:63].any()
    assert a['B'][63,2] and not a['B'][:63].any()
    assert a['C'][54,2] and a['H'][54,2]
    g['o'][54:65,2] = np.nan
    assert not check(f,g)['B'][:72].any()
