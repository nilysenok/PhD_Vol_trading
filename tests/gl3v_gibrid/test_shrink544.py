import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import shrink544 as m


def example():
    rng = np.random.default_rng(544)
    r = rng.lognormal(size=(30,3,5))
    v = np.tanh(r-1.)
    p = rng.dirichlet(np.ones(3),size=(3,5))
    return r,v,p


def test_recipient_and_permutation():
    r,v,p = example()
    a = m.priors(r,v,p)
    order = np.array([3,1,4,0,2])
    b = m.priors(r[:,:,order],v[:,:,order],p[:,order])
    r[:,:,2] = 10000.
    c = m.priors(r,v,p)
    for h in range(3):
        for i,j in enumerate(order):
            np.testing.assert_allclose(a[h,j],b[h,i],atol=2e-14)
        assert a[h,2]==c[h,2]


def test_profile_and_coverage():
    r,v,p = example()
    p[:] = 1/3
    r[0,2,1] = np.nan
    r[1,2,1:] = 0.
    r[2,0,2:] = np.nan
    ok,y,w = m.donor_rows(r,0,np.ones(5))
    assert ok.sum()==28 and ok[0] and not ok[1:3].any()
    assert w[0,0,1]==0. and not w[:,:,0].any()
    np.testing.assert_allclose(np.broadcast_to(w,y.shape).sum((1,2)),1.)
    np.testing.assert_allclose((y*w).sum(2),1/3)
    out = m.priors(r,v,p)
    for h in range(3):
        assert out[h,0][0]==out[h,0][1]
        assert out[h,0][2]==out[0,0][2]
    assert out[0,0][2][0]==28
    assert m.prior(r[:21],v[:21],0,np.ones(5))[1]==0.


def test_score_at_prior():
    w = np.ones(44)
    v = .25*w
    y = np.zeros(44)
    assert np.isclose(m.centered(v,y,w,.1),-.4)
    for center in (-1.,-.3,0.,.66,1.):
        assert m.centered(v,y,w*0,center)==m.centered(v*0,y,w,center)==center
        assert np.isclose(m.centered(v,np.exp(center*v),w,center),center,atol=1.e-14)
        assert m.centered(v,y,w,center)<=center
        assert m.centered(v,w*3,w,center)>=center


def test_physical_cut_and_changed_future():
    rng = np.random.default_rng(544)
    d = m.day
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=100)],names=d.KEY).to_frame(index=False)
    cut = x.date.iloc[82]
    def at(panel):
        g = d.design(panel)
        for name in m.edge.COMMON+['edge']:
            g[name] = np.sin(g.date.dt.dayofyear**2)
        g['width'] = .75
        g['episode'] = g.date-pd.Timedelta(days=1)
        z = d.labels(g)
        missing = [k for k in m.FEATURES if k not in z]
        z = z.merge(g[d.KEY+missing],on=d.KEY,validate='many_to_one')
        model = m.fit((g,z,None),cut)
        return [m.adjust(g[g.date==cut],h,model,True)[0] for h in d.HS]
    x['rv'] = rng.lognormal(size=len(x))
    old = at(x)
    for new in (x[x.date<=cut].copy(),x.assign(rv=x.rv.where(x.date<cut,1.e6))):
        for a,b in zip(old,at(new)):
            pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),check_exact=True)
