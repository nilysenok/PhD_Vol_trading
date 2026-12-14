import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import cov548 as m


def example(y,q):
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=len(y))],names=m.mix.KEY).to_frame(index=False)
    x['rv'] = 1.
    x['broken'] = False
    x['boundary'] = .5
    x.loc[x.ticker=='A','rv'] = y
    x.loc[x.ticker=='A','boundary'] = q*y
    x['intra'] = x.rv-x.boundary
    x = x.join(m.mix.composition(x))
    return x.join(m.contrasts(x))


def test_identity():
    gen = np.random.default_rng(548)
    y,q = gen.lognormal(size=23),gen.uniform(size=23)
    def cov(k):
        return np.cov(y[k],q[k],bias=True)[0,1]/y[k].mean()
    s = example(y,q).iloc[22]
    np.testing.assert_allclose(s.size_phase,cov(slice(17,22))-cov(slice(0,17)),atol=1.e-14)
    np.testing.assert_allclose(s.usual,q[17:22].mean()-q[:17].mean(),atol=1.e-14)
    assert abs(example(y*1.e-5,q).iloc[22].size_phase-s.size_phase)<1.e-14
    assert abs(example(y*0+1,q).iloc[22].size_phase)<1.e-14
    q[17:22] = q[17:22][::-1]
    b = example(y,q).iloc[22]
    assert b.market==s.market==0 and abs(b.usual-s.usual)<1.e-14
    assert abs(b.size_phase-s.size_phase)>1.e-5
    y[10] = 0.
    assert example(y,q).query('date==date.max()').usual.isna().all()


def test_product_and_cold_start():
    a = np.array([-.5,.5]*10)
    x = np.column_stack((a,a,a*0))
    y = np.column_stack((a,-a,a*0))
    np.testing.assert_array_equal(m.terms(x)[2][1],-m.terms(y)[2][1])
    for n in [0,20]:
        _,_,delta,fits = m.estimate(y[:n],np.exp(a[:n]))
        assert delta==0 and all(g==0 for _,g in fits)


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
        g = g.join(m.contrasts(g))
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
