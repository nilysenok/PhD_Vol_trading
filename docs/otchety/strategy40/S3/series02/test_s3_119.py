import numpy as np
from types import SimpleNamespace


def test_restore():
    from restore119 import check
    prices = np.ones((24,17))
    seat = np.zeros_like(prices,bool)
    seat[:,:2] = True
    seat[6:12,2] = True
    seat[12:18,3] = True
    seat[18:,4] = True
    f = SimpleNamespace(ds=np.arange(24),reset=np.arange(24)%6==0,row=np.arange(24)>=6,
                        fresh=prices>0,passed=prices>0,hh=prices,seat=seat,close=prices)
    f.passed[5,3] = False
    right = np.repeat(seat,9,axis=0)
    trend = np.ones_like(right)
    trend[:112,3] = False
    trend[:126,2] = False
    trend[119:121,3] = False
    p = right.astype(float)*0+100
    g = dict(k=trend,o=p,c=p,l=p,right=right,month=np.arange(len(p))//54)
    a,st,e = check(f,g)
    assert a['A'][126,2] and a['C'][126,2] and not a['H'][126,2]
    assert not st[112:126,3].any()
    assert a['B'][126,4]
    assert e[0,4]==1


def test_random():
    from restore119 import check
    from test_s3_116 import tape
    fdata,f = tape(190)
    f.passed = f.fresh.copy()
    f.seat = fdata['right'][::9]
    fdata['l'] = fdata['o']-.1
    check(f,fdata)
