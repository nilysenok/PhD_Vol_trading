import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import krug531_533 as m


def test_exit():
    a,b = m.spells([1,1,0,1,np.nan,1,0,1,1])
    np.testing.assert_allclose(a,[.5,2/3,0,.5,np.nan,.5,0,.5,2/3])
    np.testing.assert_allclose(b, [0,0,0,-.5/23,np.nan,-.5/23,0,(1-2*.6)/24,.5/23],atol=1.e-15)


def test_ties():
    x = pd.Series([0.]*23+[np.nan,1.])
    a = m.history(x)
    assert np.isnan(a[:22,:2]).all() and (a[22]==0).all()
    assert np.isnan(a[23:]).all()
    assert a[21,2]==0.


def test_prefix():
    x = pd.Series(np.random.default_rng(42).random(200))
    old = m.history(x)
    for t in (21,22,33,90,195):
        np.testing.assert_array_equal(m.history(x[:t]),old[:t])
        np.testing.assert_array_equal(m.history(x.where(x.index<t,np.nan))[:t],old[:t])


def test_truncated_rv():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=115)],names=m.KEY).to_frame(index=False)
    rng = np.random.default_rng(11)
    x['rv'] = rng.lognormal(size=len(x))
    x['transport'] = rng.random(len(x))
    cut = pd.Timestamp('2014-08-19')
    def at(a):
        u = m.day.design(a)
        u['transport'] = a.transport.to_numpy()
        u[m.SIGNALS] = np.vstack([m.history(g.transport) for _,g in u.groupby('ticker')])
        lag = u.groupby('ticker').rv.shift()
        u['speed'] = (lag-u.B)/(lag+u.B)
        z = m.day.labels(u).merge(u[m.KEY+m.FEATURES[1:]],on=m.KEY)
        model = m.fit((u,z,None),cut)
        return np.vstack([m.adjust(u[u.date==cut],h,model)[0] for h in m.HS])
    orig = at(x)
    for v in (x[x.date<=cut],x.assign(rv=x.rv.where(x.date<cut,1e9),transport=x.transport.where(x.date<=cut,0))):
        np.testing.assert_array_equal(orig,at(v))


def test_degenerate():
    w = np.ones((100,2))
    t = m.estimate(w,w[:,0],w[:,0])
    shift,info = m.predict(w,w[:,0],t)
    assert t[3]==0 and (shift==0).all() and info['n']==100
