from livecheck3 import market,check,data
from live3 import compare
import numpy as np


def test_future():
    check(170,market())


def test_prior_sell():
    d = market()
    for k in ('hour_c','hour_o','c'):
        d[k][:] = 100
    d['hour_k'][:] = True
    d['hour_o'][15,0,0] = 95
    d['hour_c'][15,8,0] = 94
    d['hour_o'][16,0,0] = 94
    d['hour_c'][16,8,0] = 110
    r = np.zeros_like(d['fresh'])
    r[12:14,0] = r[16:,0] = True
    flags = np.isin(np.arange(len(r)),[12,14,16])
    x = compare(170,d,data(d),(r,flags),'B',(1,1))
    assert x['reasons'][16,0]==2 and x['reasons'][17,0]==3
    assert x['team'][17,0] and not x['team'][16,0]
    d['hour_k'][:15] = False
    x = compare(170,d,data(d),(r,flags),'B',(1,1))
    assert x['team'][16,0]


def test_exchange():
    d = market()
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_o'][14,0,:2] = [95,105]
    d['hour_o'][15,0,:2] = [110,95]
    d['hour_c'][16,8,:2] = [107,110]
    r = np.zeros_like(d['fresh'])
    r[12:16,0] = r[16:,1] = True
    flags = np.isin(np.arange(len(r)),[12,16])
    x = compare(170,d,data(d),(r,flags),'C',(1,1))
    assert x['team'][16,0] and x['team'][17,1]
    assert not compare(170,d,data(d),(r,flags),'A',(1,1))['team'][16,1]


def test_wrapper():
    from contextlib import ExitStack
    from unittest.mock import patch
    from types import SimpleNamespace
    import live3
    import pandas as pd
    d = market()
    g = data(d)
    g['month'] = d['month'].repeat(9)
    f = SimpleNamespace(ds=pd.date_range('2018-10-01',periods=len(d['row'])),hh=d['hh'],
        close=d['c'],on=d['k'],passed=d['passed'],row=d['row'],fresh=d['fresh'])
    def stub(f,g,signal,key,lag):
        x = live3.author70.execute(g['o'],signal,g['right'],g['month'],*lag)
        return None,x,None
    with ExitStack() as stack:
        live3.setup(stack)
        stack.enter_context(patch.object(live3.dated148,'base',stub))
        teams,flags,decisions = live3.dated148.r.rank(170,f,g)
        for key in teams:
            a = dict(g,right=teams[key].repeat(9,axis=0))
            for lag in ((1,1),(2,2)):
                _,x,_ = live3.s.book70(f,a,g['k'],key,lag)
                assert not ((x['fills']>0)&~a['right']).any()
