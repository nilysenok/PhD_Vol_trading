import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import krug543_545 as m


def example():
    rng = np.random.default_rng(543)
    w = rng.normal(size=(130,9))
    s = np.where(np.arange(130)%4,0.,rng.uniform(size=130))
    r = np.exp(s+rng.normal(size=130))
    stamp = pd.Series(pd.date_range('2014-06-02',periods=65).repeat(2))
    return w,s,r,stamp


def test_change_units():
    w,s,r,stamp = example()
    def compare(a):
        p,v = m.personal(w,s*a,r,stamp)
        days,b = m.pooled([pd.DataFrame(dict(tp=stamp,r=r,v=v))])
        assert days==65
        query = m.normalize(w,s*a,p[0],p[1])
        np.testing.assert_array_equal(v,query)
        return np.exp(query[:,None]*np.array([p[4],b,p[5]]))
    for a in (1e-6,1e6):
        np.testing.assert_allclose(compare(1.),compare(a),rtol=2.e-14)


def test_weights_and_root():
    w,s,r,stamp = example()
    params,v = m.personal(w,s,r,stamp)
    assert params[3]==65
    root = params[-1]
    def derivative(g):
        return .5*(v*(1-r*np.exp(-g*v))).sum()+22*g
    assert abs(derivative(root))<1e-12
    step = 1e-5
    np.testing.assert_allclose((derivative(root+step)-derivative(root-step))/(2*step),
                               .5*(v*v*r*np.exp(-root*v)).sum()+22,rtol=1.e-9)
    z = np.ones(30)
    assert m.root(z,100*z,z,30)==1.
    assert m.root(z,.001*z,z,30)==-1.
    assert m.root(z,z,z,21)==0.
    assert m.pooled([pd.DataFrame(dict(tp=stamp,r=0.,v=v))])==(0,0.)


def test_cold_and_constant():
    w,s,r,stamp = example()
    for n in (0,1,21):
        pars,v = m.personal(w[:n],s[:n],r[:n],stamp[:n])
        assert not v.any() and pars[-2:]==(0.,0.)
    par,v = m.personal(w,np.full_like(s,.3),r,stamp)
    assert par[1]==0. and not v.any()
    par,v = m.personal(w,s,r,stamp.where(stamp.isna()))
    assert par[3]==0 and par[5]==0.


def test_age_and_group():
    x = pd.DataFrame(dict(date=list(pd.date_range('2015-01-01',periods=27))*2,
                          ticker=np.repeat(['x','y'],27)))
    v = pd.DataFrame(dict(X=np.ones(54),F=False))
    v.loc[[0,26,27],'F'] = True
    v.loc[27,'X'] = 0.
    z = m.episodes(x,v)
    assert z.iloc[1:23].eq(x.date[0]).all() and z.iloc[23:].isna().all()
    v.loc[22:,'F'] = True
    cut = x.date<=x.date[22]
    got = m.episodes(x[cut],v[cut])
    pd.testing.assert_series_equal(z[cut & x.ticker.eq('x')],got[got.index<27])


def test_truncated_weights():
    w,s,r,stamp = example()
    def past():
        ok = stamp<stamp[72]
        return m.personal(w[ok],s[ok],r[ok],stamp[ok])
    before = past()
    s[72:] = 999
    r[72:] = 999
    stamp.iloc[72:] = stamp.max()
    after = past()
    assert before[0][1:]==after[0][1:]
    np.testing.assert_array_equal(before[1],after[1])


def test_zero_weighted_response():
    z = np.full(44,.25)
    w = np.ones(44)
    y = np.zeros(44)
    assert np.isclose(m.root(z,y,w,44),-.5)
    y[:22] = 3.
    w[:22] = 0.
    assert np.isclose(m.root(z,y,w,22),-.25)
    assert np.isclose(m.root(-z,y,w,22),.25)
    assert m.root(8*z,y,w,22)==-1.
