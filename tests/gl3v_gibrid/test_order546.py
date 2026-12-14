import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug546_548 as m
from models_v2.gl3v.gibrid.mix545 import KEY


def sample():
    rng = np.random.default_rng(546)
    w = np.column_stack((rng.dirichlet(np.ones(4),110),rng.uniform(-1,1,110)))
    return w, rng.lognormal(size=110)


def test_gradient_and_hessian():
    w,y = sample()
    x = m.transform(w,m.stats(w))
    b = np.array([-.45,.2,.1,.6,-.9])
    g,h,level = m.derivatives(x,y,b)
    step = 1.e-5
    def loss(a):
        t = x@a
        return (y*np.exp(-t)+t).sum()+11*(a@a)
    for i,d in enumerate(step*np.eye(len(b))):
        assert np.isclose(g[i],(loss(b+d)-loss(b-d))/(2*step),rtol=1.e-7,atol=1.e-8)
        np.testing.assert_allclose(h[i],(m.derivatives(x,y,b+d)[0]-m.derivatives(x,y,b-d)[0])/(2*step),
                                   rtol=1.e-7,atol=1.e-8)
        assert np.isclose(m.change(x,level,b,d),loss(b+d)-loss(b),atol=1.e-11)
    assert np.linalg.eigvalsh(h).min()>=22-1.e-10


def test_order_and_margins():
    w,y = sample()
    n,norm,_,forward,fits = m.estimate(w,y)
    assert n==len(y)
    x = m.transform(w,norm)
    assert np.max(abs(forward-fits[0][0]))>.0001
    assert fits[0][1]>.0001
    assert fits[1][1]<=1.e-9 and fits[2][1]<=1.e-9
    perm = [2,0,3,4,1]
    bp,pg = m.joint(x[:,perm],y)
    np.testing.assert_allclose(fits[1][0][perm],bp,atol=2.e-11)
    np.testing.assert_allclose(m.margins(w),m.margins(w+.00001*np.array([1,-1,-1,1,0])),atol=1.e-14)
    for a in (forward,fits[0][0]):
        b = fits[1][0]
        assert m.change(x,y*np.exp(-x@b),b,a-b)>0


def test_degenerate_constraints():
    x = np.tile([1.,1.,0.,-1.],(80,1))
    for y,expected in [(np.zeros(80),[-1.,-1.,0.,1.]),(np.full(80,1000.),[1.,1.,0.,-1.])]:
        b,pg = m.joint(x,y)
        assert pg<=1.e-9
        np.testing.assert_array_equal(b,expected)
    for n in (0,1,21):
        _,_,_,f,params = m.estimate(np.ones((n,5)),np.ones(n))
        assert not f.any() and all(not b.any() and pg==0 for b,pg in params)
    with pytest.raises(ValueError):
        m.joint(x,-np.ones(len(x)))


def test_physical_cut_and_missing():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=115)],names=KEY).to_frame(index=False)
    gen = np.random.default_rng(546)
    x['boundary'],x['intra'] = gen.lognormal(size=(2,len(x)))
    x['rv'] = x.boundary+x.intra
    cut = x.date[88]
    def at(panel):
        g = m.day.design(panel).merge(panel[KEY+['boundary','intra']],on=KEY)
        for name in m.edge.COMMON[:3]:
            g[name] = .5
        g = g.join(m.mix.composition(g))
        z = m.day.labels(g).merge(g[KEY+m.FEATURES[1:]],on=KEY)
        fitted = m.fit((g,z,None),cut)
        request = g[g.date.eq(cut)][KEY+m.FEATURES].copy()
        request.loc[request.ticker=='A','market'] = np.nan
        return [m.adjust(request,h,fitted)[0].reset_index(drop=True) for h in m.day.HS]
    old = at(x)
    assert all(len(frame)==17 and np.isfinite(frame).all(axis=None) for frame in old)
    for frame in old:
        assert all(frame.loc[0,k]==frame.v0[0] for k in m.K)
        assert all(frame[k].ne(frame.d5).any() for k in m.K)
    x.loc[x.date.ge(cut),['boundary','intra','rv']] *= 10000.
    for q in (x,x[x.date<=cut]):
        for a,b in zip(old,at(q)):
            pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_long_bounded_design():
    rng = np.random.default_rng(546)
    x = np.asfortranarray(np.tanh(rng.normal(size=(219,5))))
    b = rng.uniform(-.55,.55,5)
    y = rng.lognormal(size=219)
    with np.errstate(all='raise'):
        g,h,level = m.derivatives(x,y,b)
        assert np.isfinite(g).all() and np.isfinite(h).all()
        np.testing.assert_allclose(level,y*np.exp(-(x*b).sum(1)),rtol=1.e-14)
        assert m.joint(x,y)[1]<=1.e-9
