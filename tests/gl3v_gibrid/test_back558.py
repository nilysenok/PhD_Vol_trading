import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug558_560 as k


def pairs():
    dates = pd.bdate_range('2014-10-01',periods=69)
    y = np.arange(47)%5
    g = pd.DataFrame(dict(date=dates[:47],tp=dates[22:],ticker='S',h=22,y=y,
                          B=1.,jump=y*.2,drop_train=False))
    for j in k.K:
        g[[f'm{j}',f'v{j}',f'last{j}',f'missing{j}']] = k.filt.filter_before(
            np.arange(47)%7-3.,.97,.8)
    return g


def parameters(phi):
    return {i:dict(phi=phi,lam=.8) for i in k.K}


def test_cold_zero_and_stationary():
    g = pairs()
    assert k.stats(g.iloc[:21],22,parameters(.8))==(21,None)
    a = k.stats(g.assign(y=0.,jump=0.),22,parameters(.8))
    b = k.stats(g,22,parameters(0.))
    k.finish({'cold':(2,None),'a':a,'b':b})
    for p in b[1].values():
        assert p['c']+p['d']==pytest.approx((g.y.sum()+22)/69.)
        assert p['H']==p['G']==0.
    for p in a[1].values():
        assert p['c']==p['d']==pytest.approx(11/69.)


def test_parent_and_optimum():
    g = pairs()
    a = k.stats(g,22,parameters(.97))
    b = k.stats(g.assign(y=g.y*7),22,parameters(.97))
    k.finish({'first':a,'other':b})
    for key,p in a[1].items():
        y = b[1][key]
        assert p['parent']==pytest.approx(y['G']/(y['H']+k.RIDGE))
        bound = 1.98*(p['c']+p['d']*(key[1]=='T'))
        beta = p['beta']
        grad = beta*p['H']-p['G']+k.RIDGE*(beta-p['parent'])
        assert abs(beta-np.clip(beta-grad,-bound,bound))<1.e-14
        assert p['c']+p['d']-.5*abs(beta)>0


def test_only_mature_labels():
    g = pairs()
    cut = g.tp.iloc[29]
    def solve(table):
        subset = k.mem.mature((None,table,None),cut)
        return k.stats(subset,22,parameters(.97))
    first = solve(g)
    assert first[0]==29
    g.loc[g.tp.ge(cut),'y'] = 1.e8
    assert solve(g)==first==solve(g[g.tp.lt(cut)])
    g.loc[g.index[0],'drop_train'] = True
    assert solve(g)[0]==28
