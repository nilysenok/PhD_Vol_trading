import numpy as np
from models_v2.gl3v.gibrid import shift547 as m


def test_importance_and_solver():
    c = np.arange(100)%4
    recent = np.arange(100)>=52
    w,n = m.frequencies(c,recent)
    assert (w==1).all()
    c[recent] = 2
    w,n = m.frequencies(c,recent)
    assert np.isclose(w.sum(),len(c)) and w[-1]>w[0]
    x = np.tanh(np.random.default_rng(42).normal(size=(100,5)))
    r = np.linspace(0,3,len(x))
    b,pg = m.order.joint(x,r,w)
    g = (w[:,None]*(1-r*np.exp(-m.order.product(x,b)))[:,None]*x).sum(0)+22*b
    assert pg<=1.e-9 and m.order.residual(b,g)<=1.e-9
    np.testing.assert_array_equal(m.frequencies(c,~(c>=0))[0],np.ones(100))


def test_transfer():
    c = np.arange(100)%3
    a = np.arange(100)<50
    z = np.sin(np.arange(100))
    y = np.exp(.5*z)
    b,d,mask,center = m.drift(c,z,y,a)
    assert b>0 and d<0 and mask==7
    np.testing.assert_allclose(m.drift(c,z,y*np.where(a,5.,.04),a),(b,d,mask,center),atol=1.e-12)
    for r in (np.where(a,y,1/y),y*0):
        assert m.drift(c,z,r,a)[0]==0.
    assert m.drift(a.astype(int),z,y,a)[0]==0.
    assert m.drift(c,z*0,y,a)[0]==0.


def test_trust():
    x = np.zeros((45,5))
    grid,p = m.grid_info(x,True)
    assert len(grid)==3
    counts = np.array([sum(abs(i-j)>=22 for j in [0,22,44]) for i in range(45)])
    np.testing.assert_allclose(p,np.mean(counts/(counts+1)))
    assert m.grid_info(x[:21],True)[1]==0.
    near,far = m.support(np.array([[0.]*5,[1.]*5]),grid).sum(1)
    assert near==3 and far<near
    for v in [-1.,.6,1.]:
        lam = far/(far+1)
        def loss(q):
            return 3*q-np.log(3*q)-1
        assert loss(1+lam*np.expm1(-v))<=(1-lam)*loss(1.)+lam*loss(np.exp(-v))


def test_thresholds():
    w = np.array([[5/44,5/44,17/44,17/44,0.],[.25,.25,.125,.375,.3]])
    np.testing.assert_array_equal(m.cells(w),[0,3])
def test_physical_cut_and_missing():
    import pandas as pd
    from models_v2.gl3v.gibrid.mix545 import KEY
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=370)],names=KEY).to_frame(index=False)
    gen = np.random.default_rng(546)
    x['boundary'],x['intra'] = gen.lognormal(size=(2,len(x)))
    x['rv'] = x.boundary+x.intra
    cut = x.date[340]
    def at(panel):
        g = m.day.design(panel).merge(panel[KEY+['boundary','intra']],on=KEY)
        for name in m.mix.edge.COMMON[:3]:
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
        assert frame[63].ne(frame.d5).any()
    x.loc[x.date.ge(cut),['boundary','intra','rv']] *= 10000.
    for q in (x,x[x.date<=cut]):
        for a,b in zip(old,at(q)):
            pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_projection_at_iteration_limit():
    rng = np.random.default_rng(42)
    x = np.tanh(rng.normal(size=(2300,5)))
    y = rng.lognormal(size=2300)
    w = rng.uniform(.25,1.25,2300)
    with np.errstate(all='raise'):
        assert np.isfinite(np.dot(w,w))
        b,pg = m.order.joint(x,y,w,1.e-18)
        assert pg<=1.e-9
        assert pg==m.order.residual(b,m.order.derivatives(x,y,b,w)[0])
