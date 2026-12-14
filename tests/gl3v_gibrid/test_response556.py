import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import response556 as r, stable556 as s
from test_risk554 import markets
from test_arrival549 import data, build


def test_block_deletion():
    x,z = np.random.default_rng(550).uniform(.01,2,(2,4,50))
    x[1,10:20] = np.nan
    x[2,:40] = 0.
    z[3,10:] = 0.
    def a(i,skip):
        ix = [k for k in range(50) if k//10!=skip and np.isfinite(x[i,k])]
        u = z[i,ix]
        v = x[i,ix]**2
        return sum((u[j]*v[k]-u[k]*v[j]) for j in range(len(ix)) for k in range(j+1,len(ix)))/(u.sum()*v.sum())
    base = np.array([a(i,-1) for i in range(4)])
    got = s.stability(x,z,base)
    np.testing.assert_array_equal(got[:,1],[1,.8,1,1])
    for i in range(2):
        expected = got[i,1]/(1+sum((base[i]-a(i,j))**2 for j in range(5)))
        assert got[i,0]==pytest.approx(expected,abs=1.e-14)
    assert (got[2:,0]==0.).all()


def test_peer_observability():
    x = r.day.design(data(9))
    v,m = markets(x)
    a = s.align(x,v,m)[0]
    # The donor has no next session, but its last observation is known.
    b = s.align(x[~((x.ticker=='B') & (x.date>=v.index[6]))],v,m)[0]
    ix = x.ticker.eq('A') & x.date.eq(v.index[6])
    pd.testing.assert_frame_equal(a.loc[ix],b.loc[a.index[ix]],check_exact=True)
    m['A'].iloc[5,7] *= 2.
    c = s.align(x.sample(frac=1,random_state=33),v,m)[0].reindex(x.index)
    cols = s.OTHER+['peer_a','peer_x']
    pd.testing.assert_frame_equal(a.loc[ix,cols],c.loc[ix,cols],check_exact=True)
    assert a.loc[ix,'lead'].item()!=c.loc[ix,'lead'].item()
    for name in m:
        if name!='A':
            m[name].iloc[5,:] = np.nan
    d = s.align(x,v,m)[0]
    assert (d.loc[ix,cols]==0.).all(axis=None)
    assert np.isfinite(d.loc[ix,'lead']).all()


def test_group_and_priors():
    idx = {t:np.arange(45) for t in 'ABCDEFG'}
    slopes = {t:i/10 for i,t in enumerate(idx)}
    scores = {('A',t):np.full(45,i/10) for i,t in enumerate('BCDEFG')}
    meta = s.transfer('A',slopes,idx,(None,scores))
    assert meta['close']==3 and meta['donors']==6
    assert meta['m63']==pytest.approx(.35) and meta['v63']==pytest.approx(.35)
    scores['A','G'][-23:] = -.5
    meta = s.transfer('A',slopes,idx,(None,scores))
    assert meta['close']==2 and meta['m63']==pytest.approx((.45+.30)/2)
    assert meta['max_shift']>0.
    idx['F'] = np.arange(43)
    assert s.transfer('A',slopes,idx,(None,scores))['close']<2
    for v in scores.values():
        v[:] = .1
    assert s.similar('A',slopes,idx,(None,scores))==set()
    assert s.prior({},set())==(0.,0.)
    assert s.prior({'A':.1,'B':.3},{'A'})==(.2,.2)
    q = np.array([[1.,np.nan,2.],[1.,0.,np.nan],[1.,0.,0.]])
    actual = s.cosine(q,np.array([[1.,1.,np.nan],[0.,0.,1.],[-1.,1.,2.]]))
    assert np.isnan(actual[:2]).all() and actual[2]==pytest.approx(-1/np.sqrt(6))


def test_optimum():
    x = np.eye(4)[np.tile(np.arange(4),12)]
    y = np.tile([0.,20.,1.,1.],12)
    b,pg = r.optimum(x,y,-.55)
    assert pg<=1.e-9 and b[1]==1 and -.55<b[-1]<0.
    with pytest.raises(ValueError):
        r.optimum(x,-y)


def test_no_future_and_support():
    x = data(134)
    cut = x.date[112]
    v,m = markets(x)
    def run(x,v,m):
        frame,targets,_ = build(x)
        panel = s.attach(frame,targets,v,m)
        train = r.mem.mature(panel,cut)
        model = r.fit(panel,cut)
        query = panel[0].loc[frame.date.eq(cut),s.KEY+r.FEATURES].copy()
        query.loc[query.ticker.eq('C'),'reliable'] = np.nan
        out = []
        for h in r.day.HS:
            f,diag = r.adjust(query,h,model)
            assert sum(p['available'] for p in diag)==48
            assert f.loc[query.ticker.eq('C')].iloc[0].nunique()==1
            g = train[train.h.eq(h)&train.ticker.eq('A')]
            g = g.loc[r.support(g)]
            xs,stats = r.inputs(g)
            assert [a.shape[1] for a in xs]==[40,41,41,41,42,42,41,41]
            assert np.square(xs[2][:,-1]).sum()==pytest.approx(np.square(xs[3][:,-1]).sum())
            _,_,(n,(_,fits,meta)) = model[1][h,'A']
            assert n==len(g)
            for i,(b,pg) in enumerate(fits):
                a = xs[i]
                grad = np.sum(a*(1-(g.y/g.B).to_numpy()*np.exp((-a*b).sum(1)))[:,None],axis=0)+22*b
                grad[-1] -= 22*(meta['m63'] if i==6 else meta['v63'] if i==7 else 0.)
                assert r.order.residual(b,grad)<1.e-9
            out.append(f.reset_index(drop=True))
        return out
    old = run(x,v,m)
    x.loc[x.date.ge(cut),'rv'] *= 1.e6
    m['B'].loc[cut:] = np.nan
    v.loc[cut:] = 1.
    for new in (run(x,v,m),run(x[x.date<=cut],v.loc[:cut],{k:w.loc[:cut] for k,w in m.items()})):
        for f,g in zip(old,new):
            pd.testing.assert_frame_equal(f,g,check_exact=True)
