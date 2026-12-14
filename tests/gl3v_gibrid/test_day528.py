import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import krug528_530 as m


def panel():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=m.KEY).to_frame(index=False)
    return x.assign(rv=np.random.default_rng(42).lognormal(size=len(x)))


def test_cut():
    a = panel()
    cut = pd.Timestamp('2014-07-26')
    def at(a):
        x = m.design(a)
        return x[x.date==cut],m.fit((x,m.labels(x),None),cut)
    q,j = at(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,1e9))):
        g,k = at(b)
        for h in m.HS:
            pd.testing.assert_frame_equal(k[h],j[h],check_exact=True)
            np.testing.assert_allclose(m.adjust(g,h,k)[0],m.adjust(q,h,j)[0],rtol=0,atol=0)


def test_pooled():
    r = np.ones((3,17))
    r[0] = 100
    r[1] = 0
    r[2,0] = np.nan
    r[2,1] = 60
    s = m.factors(r)
    np.testing.assert_allclose(s[5],s.common)
    r[:,0] = np.nan
    s = m.factors(r)
    np.testing.assert_allclose(s.loc[0,list(m.K)],s.common[0])
    np.testing.assert_allclose(m.factors(r[:0])[list(m.K)],1.)


def test_objective():
    r = np.random.default_rng(24).lognormal(size=(37,17))
    r[1,2] = np.nan
    r[2] = 0
    trace = []
    c = m.factors(r,trace).common[0]
    def cost(a,d):
        f = a*d[:,None]
        return (np.nansum(r/f+np.where(np.isnan(r),np.nan,np.log(f)))
                +17*(c/a+np.log(a)).sum()+17*(1/d+np.log(d)).sum())
    assert np.max(np.diff([cost(*p) for p in trace]))<1.e-9


def test_daily():
    x = m.labels(m.design(panel())).query('h==5').iloc[1:]
    d = m.decompose(x,x.B)
    r = x.y/x.B
    assert np.isclose(d['total'],(r-np.log(r)-1).groupby(x.ticker).mean().mean())
