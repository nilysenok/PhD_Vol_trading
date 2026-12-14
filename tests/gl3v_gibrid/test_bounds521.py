import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import bounds521 as m


def panel():
    d = pd.date_range('2014-06-01',periods=242)
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),d],names=m.KEY).to_frame(index=False)
    x['rv'] = np.random.default_rng(521).lognormal(size=len(x))
    return x


def test_order():
    v = np.array([[5.,4.,1.01],[5.,2.,1.9],[1.,2.,3.],[1e100,1e99,1.00001],[3.,2.,1.]])
    out,ok = m.project(v,np.ones(5))
    np.testing.assert_array_equal(ok,[True,True,False,True,False])
    np.testing.assert_array_equal(out[[1,2,4]],v[[1,2,4]])
    d = np.log(out[ok]-1)
    assert (np.diff(d,axis=1)<=0).all()
    assert ((d@np.array([-17.,21.,-4.]))<1e-10).all()
    t = np.array(m.HS)
    np.testing.assert_allclose(d[0],np.polyval(np.polyfit(t,np.log(v[0]-1),1),t))


def test_downside():
    for v in [.1,.5,.95]:
        for r in [.02,.5,.8,1.,2.,40.]:
            p = min(1.,max(v,r))
            q = np.linspace(1.,1./v,4096)
            assert r*(1/p-1)+np.log(p) <= np.min(r*(q-1)-np.log(q))+1.e-14


def test_fit():
    a = panel()
    data = m.memory.dataset(a)
    cut = a.date.iloc[202]
    _,tab = m.fit(data,cut)
    for (h,sgn,t),row in tab.iterrows():
        z = data[1]
        g = z[(z.ticker==t)&(z.h==h)&(np.sign(z.offset)==sgn)&(z.tp<cut)]
        assert np.isfinite(row.limit)==(g.quarter.nunique()>=2)
        assert np.isfinite(row.lo)==(len(g)>=22)
        if len(g)>=22:
            assert row.lo==min(1.,sorted(g.r)[int(np.ceil(len(g)/4))-1])
            assert row.hi==max(1.,sorted(g.r)[int(np.ceil(3*len(g)/4))-1])


def test_truncate():
    a = panel()
    cut = a.date.iloc[210]
    def run(x):
        data = m.memory.dataset(x)
        pars = m.fit(data,cut)
        q = data[0].loc[data[0].date.eq(cut)]
        return pd.concat([m.adjust(q,h,pars)[0].set_axis(q.ticker) for h in m.HS])
    p = run(a)
    assert (p[5]>=p[0]).all()
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        pd.testing.assert_frame_equal(p,run(b),check_exact=True)
    data = m.memory.dataset(a)
    cold = m.fit(data,a.date.iloc[10])
    q = data[0].loc[data[0].date.eq(cut)]
    assert m.adjust(q,22,cold)[0].nunique(axis=1).eq(1).all()
