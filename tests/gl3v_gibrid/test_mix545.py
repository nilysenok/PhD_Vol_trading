import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import mix545 as m


def panel():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=115)],names=m.KEY).to_frame(index=False)
    gen = np.random.default_rng(545)
    x['boundary'],x['intra'] = gen.lognormal(size=(2,len(x)))
    x['rv'] = x.boundary+x.intra
    x['broken'] = False
    return x


def test_sign_age_and_missing():
    a = np.array([3,5,-2,0,-1,np.nan,4,0,9])
    np.testing.assert_allclose(m.persistence(a),[.5,.5,2/3,0,.5,0,.5,0,2/5])
    np.testing.assert_allclose(m.persistence(a[:6]),m.persistence(a)[:6])


def test_profile():
    x = panel()
    v = m.composition(x)
    scaled = x.copy()
    scaled[['boundary','intra','rv']] *= 8
    pd.testing.assert_frame_equal(v,m.composition(scaled),check_exact=True)
    scaled.loc[:114,'boundary'] *= 10
    scaled['rv'] = scaled.boundary+scaled.intra
    other = m.composition(scaled)
    np.testing.assert_array_equal(other.market[:115],v.market[:115])
    assert not np.allclose(other.personal[22:115],v.personal[22:115])
    x.loc[30,'broken'] = True
    broken = m.composition(x)
    assert broken.personal[31:53].isna().all() and np.isfinite(broken.personal[53])
    assert broken.market[146:168].isna().all()
    # Identical shares regardless of the scale of total energy.
    x['boundary'] = .5*x.rv
    x['intra'] = x.boundary
    assert (m.composition(x).personal.dropna()==0).all()


def test_sum_and_small_sample():
    rng = np.random.default_rng(545)
    w,s = rng.random((85,5)),rng.random((85,2))
    y = rng.lognormal(size=len(w))
    for n in (0,10,85):
        p = m.estimate(w[:n],s[:n],y[:n],y[:n],y[:n]*0,22)
        u,f = m.response(w,s,22,p)
        assert np.isfinite(f).all() and (f>0).all() and 0<p[1]<1
        assert np.all(f[:,1]>=p[1])
        if n<22:
            assert (u==1).all() and (f==1).all()
        silent = (*p[:-1],(0.,0.,0.))
        assert (m.response(w,s,22,silent)[1]==1).all()


def test_truncation_fixed_query():
    x = panel()
    cut = x.date[88]
    def at(panel):
        g = m.day.design(panel).merge(panel[m.KEY+['boundary','intra']],on=m.KEY)
        for name in m.edge.COMMON[:3]:
            g[name] = .5
        g = g.join(m.composition(g))
        z = m.day.labels(g).merge(g[m.KEY+m.FEATURES[1:]],on=m.KEY)
        z = z.merge(g[m.KEY+['boundary','intra']].rename(columns={'date':'tp'}),on=['ticker','tp'])
        fitted = m.fit((g,z,None),cut)
        request = g[g.date.eq(cut)][m.KEY+m.FEATURES]
        return [m.adjust(request,h,fitted)[0].reset_index(drop=True) for h in m.day.HS]
    old = at(x)
    assert all(len(frame)==17 and np.isfinite(frame).all(axis=None) for frame in old)
    assert any(frame[5].ne(frame.d5).any() for frame in old)
    x.loc[x.date.ge(cut),['boundary','intra','rv']] *= 10000.
    for q in (x,x[x.date<=cut]):
        for a,b in zip(old,at(q)):
            pd.testing.assert_frame_equal(a,b,check_exact=True)
