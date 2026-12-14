import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import krug525_527 as m


def example():
    dates = pd.date_range('2014-06-01',periods=115)
    p = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),dates],names=m.KEY).to_frame(index=False)
    p['rv'] = np.random.default_rng(525).lognormal(size=len(p))
    return p


def test_posterior():
    a = np.ones((5,22))
    a[1,13:] = 4
    a[2,13] = 4
    a[3,11:18] = 2
    a[4,[11,13,15,17,19,20,21]] = 2
    w,x,r = m.posterior(a)
    assert w.shape==(5,23)
    np.testing.assert_allclose(w.sum(1),1)
    assert not x[0].any() and r[0]==0
    assert w[1,2]>.9 and w[2,13]>w[2,2]
    assert r[3]>0>r[4]
    for p,q in zip((w,x,r),m.posterior(a*8)):
        np.testing.assert_allclose(p,q,atol=2.e-14)
    np.testing.assert_allclose(m.posterior(1/a)[1],-x,atol=1.e-14)


def test_matching():
    p = example()
    t = p.date.iloc[70]
    p = p.drop(index=69)
    b = m.dataset(p)[0]
    assert b.loc[(b.date==t)&(b.ticker!='A'),'shared'].isna().all()
    assert b.loc[(b.date==t)&(b.ticker=='A'),'shared'].notna().all()
    assert b.loc[b.date==p.date.iloc[82],'shared'].notna().all()
    reduced = m.dataset(p[(p.date<t)|(p.ticker=='A')])[0]
    left = b[b.ticker=='A']
    right = reduced[reduced.ticker=='A']
    pd.testing.assert_frame_equal(left[left.date<=t],right[right.date<=t],check_exact=True)
    assert right.loc[right.date>t,'shared'].isna().all()
    assert left.loc[left.date>t,'shared'].notna().any()


def test_self():
    w = np.zeros((1,17,11))
    w[0,0,0] = 1
    a = m.aligned(w,w)
    assert a[0,0]==0
    w[0,1,0] = 1
    assert abs(m.aligned(w,w)[0,0]-(10/11)/16)<1.e-14


def test_cut():
    p = example()
    t = p.date.iloc[104]
    def run(a):
        u = m.dataset(a)
        q = u[0].loc[u[0].date.eq(t)]
        model = m.fit(u,t)
        return pd.concat([m.adjust(q,h,model)[0].set_axis(q.ticker) for h in m.HS])
    v = run(p)
    pd.testing.assert_frame_equal(v,run(p[p.date<=t]),check_exact=True)
    p.loc[p.date>=t,'rv'] *= 1.e12
    pd.testing.assert_frame_equal(v,run(p),check_exact=True)
    for k in m.K:
        assert (v[k]!=v[0]).any()
