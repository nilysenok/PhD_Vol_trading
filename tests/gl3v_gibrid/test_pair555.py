import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug555_557 as r, pair555 as l
from test_risk554 import markets
from test_arrival549 import data, build


def test_order_and_energy():
    rng = np.random.default_rng(555)
    x,z,p = rng.normal(size=(3,8,50))
    x[:,::4] = np.nan
    got = pd.DataFrame(l.profiles(x,z,p),columns=l.FIELDS)
    for i,a in got.iterrows():
        slots = np.where(np.isfinite(x[i]))[0]
        q = x[i,slots]**2
        q /= q.sum()
        v = q*((x[i,slots]<0)-q[x[i,slots]<0].sum())
        diff = (slots[None,:]-slots[:,None])/50.
        for arr,fields in ((z,['lead','gap_order','dir_order']),(p,['lag_order','gap_lag','dir_lag'])):
            u = np.maximum(arr[i,slots],0.)
            u /= u.sum()
            ref = [np.sum(np.outer(u,w)*t) for w,t in
                   [(q,np.sign(diff)),(q,diff*abs(diff)),(v,np.sign(diff))]]
            np.testing.assert_allclose(a[fields],ref,rtol=0.,atol=2.e-15)
    for sign in (-1.,1.):
        mono = pd.DataFrame(l.profiles(sign*abs(x),z,p),columns=l.FIELDS)
        assert (mono[['tv','vv_time','dir_lag','dir_order']]==0.).all(axis=None)
        assert (mono.down_share==float(sign<0)).all()
    assert np.isnan(l.profiles(np.zeros_like(x),z,p)).all()
    assert np.isnan(l.profiles(x,-abs(z),p)).all()


def test_mask():
    g = r.day.design(data(9))
    v,m = markets(g)
    a = l.align(g,v,m)
    m['Q'].iloc[4,[0,3,-1]] = np.nan
    b = l.align(g,v,m)
    personal = g.ticker.eq('Q') & g.date.eq(v.index[5])
    assert b.loc[personal,'pair_share'].item()==46/50
    pd.testing.assert_frame_equal(a.loc[~personal],b.loc[~personal],check_exact=True)
    for val in m.values():
        val *= 2.
    np.testing.assert_allclose(l.align(g,v,m),b,atol=1.e-12,rtol=0.,equal_nan=True)
    v.iloc[4,3] = np.nan
    assert l.align(g,v,m).loc[g.date.isin(v.index[5:7])].isna().all(axis=None)
    m['Q'].iloc[2,2:] = np.nan
    assert l.align(g,v,m).loc[g.date.eq(v.index[3]) & g.ticker.eq('Q')].isna().all(axis=None)
    g.loc[g.ticker.eq('B')&g.date.eq(v.index[2]),'broken'] = True
    assert l.align(g,v,m).loc[g.date.eq(v.index[3]) & g.ticker.eq('B')].isna().all(axis=None)
    with pytest.raises(ValueError):
        l.align(g,v,{})


def test_personal():
    g = r.day.design(data(9))
    v,m = markets(g)
    g = g[~(g.ticker.eq('B') & g.date.eq(v.index[6]))]
    a = l.align(g,v,m)
    v.iloc[6] = np.nan
    b = l.align(g,v,m)
    pd.testing.assert_frame_equal(a.loc[g.ticker.eq('B')],b.loc[g.ticker.eq('B')],check_exact=True)


def test_coefficients_and_no_future():
    x = data(170)
    cut = x.date[145]
    index, stocks = markets(x)
    def run(panel, v, grids):
        g,z,_ = build(panel)
        g = g.join(l.align(g,v,grids))
        z = z.merge(g[l.KEY+l.FIELDS],on=l.KEY)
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
        n,results = r.estimate(train)
        assert len(results)==8 and r.estimate(train.iloc[:22])[1] is not None
        assert n==len(train)
        for j,(fit,b,pg) in enumerate(results):
            k = j
            X,_ = r.design(r.inputs(train)[k],fit)
            ratio = train.y.to_numpy()/train.B.to_numpy()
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
