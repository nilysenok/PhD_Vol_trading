import numpy as np
from checkday3 import tape
from fill161 import forecast,dated148
import author70,peer70


def market(n=40):
    d = {k:v[:n] for k,v in tape().items()}
    rng = np.random.default_rng(44)
    o = rng.normal(100.,1.,size=(9*n,17))
    o[rng.random(o.shape)<.03] = np.nan
    k = rng.random(o.shape)>.13
    for i in range(len(o)):
        gap = ~np.isfinite(o[i])
        k[i,gap] = k[i-1,gap] if i else False
    d['k'] = k[8::9].copy()
    return d,dict(o=o,k=k)


def test_fill():
    d,g = market()
    events = d['row']&(np.arange(len(d['row']))%3==0)
    for lag in ((1,1),(1,2),(2,1),(2,2)):
        for key in 'ABCDE':
            x = forecast(d,g,events,key,lag)
            if key in 'AE':
                right = x['team'].repeat(9,axis=0)
                for mod in (author70,peer70):
                    ref = mod.execute(g['o'],g['k'],right,dated148.clock(right),*lag)
                    for k,v in ref.items():
                        np.testing.assert_array_equal(x[k],v)
            for i in (12,15,30,39):
                short = {k:v[:i+1].copy() for k,v in d.items()}
                for k in ('fresh','passed','hh','c','k'):
                    short[k][-1] = 0
                clip = {k:v[:(i+1)*9].copy() for k,v in g.items()}
                clip['o'][-9:] = np.nan
                clip['k'][-9:] = clip['k'][-10]
                y = forecast(short,clip,events[:i+1],key,lag)
                for k in ('team','protection'):
                    np.testing.assert_array_equal(y[k],x[k][:i+1])


def test_purchase_and_delayed_sale():
    d,g = market(18)
    d['passed'][:] = d['fresh'][:] = True
    d['hh'][:] = np.linspace(.80,.10,17)
    d['hh'][14:,3:6] = 1
    g['o'][:] = 100
    g['k'][:] = False
    g['k'][13*9:,0:2] = True
    g['k'][14*9-1:,1] = False
    a = forecast(d,g,d['row'],'A',(2,2))
    b = forecast(d,g,d['row'],'D',(2,2))
    assert a['protection'][14,0] and not a['protection'][14,1]
    assert not b['protection'][14].any() and not a['protection'][15,0]
    assert a['orders'][14*9-1,1]==-1


def test_second_chance():
    d,g = market(18)
    d['passed'][:] = d['fresh'][:] = True
    d['hh'][:] = np.linspace(.80,.10,17)
    d['hh'][13:,3] = 1
    d['c'][:] = 100
    g['k'][:] = False
    x = forecast(d,g,d['row'],'B',(1,1))
    assert x['protection'][14,2] and not x['team'][14,3]
    assert not x['team'][15,2]


def test_dispatch():
    import fill161
    import pandas as pd
    from types import SimpleNamespace
    from contextlib import ExitStack
    from unittest.mock import patch
    d,g = market(48)
    g['month'] = d['month'].repeat(9)
    f = SimpleNamespace(ds=pd.date_range('2015-01-05',periods=len(d['row'])),hh=d['hh'],
        close=d['c'],on=d['k'],passed=d['passed'],row=d['row'],fresh=d['fresh'])
    def stub(f,g,signal,key,lag):
        x = author70.execute(g['o'],signal,g['right'],g['month'],*lag)
        return None,x,None
    with ExitStack() as stack:
        fill161.setup(stack)
        stack.enter_context(patch.object(dated148,'base',stub))
        teams,flags,decisions = dated148.r.rank(161,f,g)
        for key in teams:
            a = dict(g,right=teams[key].repeat(9,axis=0))
            for lag in fill161.r.DELAYS.values():
                _,x,_ = fill161.s.book70(f,a,g['k'],key,lag)
                assert not ((x['fills']>0)&~a['right']).any()


def test_invalid_market():
    import pytest
    d,g = market()
    g['o'][200,0] = np.nan
    g['k'][200,0] = not g['k'][199,0]
    with pytest.raises(AssertionError,match='missing close'):
        forecast(d,g,d['row'],'A',(2,1))
