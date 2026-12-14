import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import risk554 as r, lead554 as l
from test_arrival549 import data, build


def markets(g):
    dates = pd.Index(sorted(g.date.unique()))
    rng = np.random.default_rng(554)
    def grid():
        return pd.DataFrame(np.exp(rng.normal(0,.01,(len(dates),51))),index=dates)
    return grid(), {t:grid() for t in g.ticker.unique()}


def test_order():
    rng = np.random.default_rng(455)
    z,q = [l.masses(rng.random((8,50)))[1] for _ in range(2)]
    ref = sum(z[:,i]*q[:,j]-z[:,j]*q[:,i] for i in range(50) for j in range(i+1,50))
    np.testing.assert_allclose(l.order(z,q),ref,atol=1.e-14)
    np.testing.assert_allclose(l.order(z[:,::-1],q[:,::-1]),-ref,atol=1.e-14)
    np.testing.assert_array_equal(l.order(z,z),np.zeros(len(z)))
    a = np.eye(50)
    assert l.order(a[[0]],a[[49]])[0] == 1.
    assert l.order(a[[49]],a[[0]])[0] == -1.


def test_dates_and_missing_index():
    g = r.day.design(data(9))
    v,m = markets(g)
    v.iloc[1,3] = np.nan
    got = l.align(g,v,m)
    assert got.loc[g.date.isin(v.index[:4])].isna().all(axis=None)
    assert got.loc[g.date.eq(v.index[4])].notna().all(axis=None)
    m['Q'].iloc[4,5] = np.nan
    assert l.align(g,v,m).loc[g.date.eq(v.index[5])].isna().all(axis=None)
    v.iloc[6] = 1.
    assert l.align(g,v,m).loc[g.date.eq(v.index[7])].isna().all(axis=None)
    with pytest.raises(ValueError):
        l.changes(v.iloc[:,:50])


def test_peer_and_personal_dates():
    g = r.day.design(data(9))
    v,m = markets(g)
    g = g[~(g.ticker.eq('B') & g.date.eq(v.index[6]))]
    a = l.align(g,v,m)
    m['B'].iloc[6] *= 3.
    m['B'].iloc[5,12] *= 2.
    b = l.align(g,v,m)
    cols = ['peer_energy','common_order','tm','mm']
    ix = g.ticker.eq('B') & g.date.eq(v.index[7])
    pd.testing.assert_frame_equal(a.loc[ix,cols], b.loc[ix,cols],check_exact=True)
    assert not a.loc[ix,'eq_energy'].equals(b.loc[ix,'eq_energy'])
    for mat in m.values():
        mat *= 8.
    np.testing.assert_allclose(l.align(g,v,m),b,rtol=0.,atol=1.e-12,equal_nan=True)


def test_coefficients_and_no_future():
    x = data(170)
    cut = x.date[145]
    index, stocks = markets(x)
    def run(panel, v, grids):
        g,z,_ = build(panel)
        g = g.join(l.align(g,v,grids))
        z = z.merge(g[l.KEY+l.FIELDS],on=l.KEY)
        z['boundary'], z['intra'] = .3*z.y, .7*z.y
        params = r.fit((g,z,None),cut)
        request = g.loc[g.date.eq(cut),l.KEY+r.FEATURES].copy()
        request.loc[request.ticker.eq('A'),'lead'] = np.nan
        out = []
        for h in r.day.HS:
            frame, diag = r.adjust(request,h,params)
            assert frame.iloc[0].nunique()==1
            assert np.isfinite(frame).all(axis=None) and frame.gt(0.).all(axis=None)
            assert max(d['pg'] for d in diag)<=1.e-9 and sum(d['available'] for d in diag)==48
            out.append(frame.reset_index(drop=True))
        train = r.mem.mature((g,z,None),cut).query("ticker=='A' and h==22")
        assert r.estimate(train.iloc[:21])[1] is None
        n,(fits,c,results) = r.estimate(train)
        assert 0 < c < 1 and len(results)==10
        assert n==len(train)
        for j,(b,pg) in enumerate(results):
            k = r.DESIGN[j]
            X,_ = r.design(r.inputs(train)[k],fits[k])
            ratio = train.y.to_numpy()/train.B.to_numpy()
            if j in r.O:
                ratio *= .3/c
            if j in r.I:
                ratio *= .7/(1-c)
            grad = np.sum(X*(1-ratio*np.exp(np.sum(-X*b,axis=1)))[:,None],axis=0)+22*b
            assert np.abs(b-np.clip(b-grad,-1.,1.)).max() < 1.e-9
        return out
    old = run(x,index,stocks)
    x.loc[x.date.ge(cut),'rv'] *= 1.e7
    index.loc[cut:] = 1.
    stocks['Q'].loc[cut:] = np.nan
    for new in (run(x,index,stocks),run(x[x.date<=cut],index.loc[:cut],{k:v.loc[:cut] for k,v in stocks.items()})):
        for f,g in zip(old,new):
            pd.testing.assert_frame_equal(f,g,check_exact=True)


def test_zero_parts_and_positive_scale():
    g,z,_ = build(data(80))
    v,m = markets(g)
    z = z.merge(g[l.KEY].join(l.align(g,v,m)),on=l.KEY).query("ticker=='B' and h==1")
    z['y'] = 0.
    z['intra'] = 0.
    z['boundary'] = 0.
    n,params = r.estimate(z)
    assert n>=22 and params[1]==.5
    assert (r.predicted(z,params)>0.).all()
    z['boundary'] = 1.
    with pytest.raises(ValueError):
        r.estimate(z)
