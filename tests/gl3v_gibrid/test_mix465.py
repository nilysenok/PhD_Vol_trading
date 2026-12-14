import numpy as np
import pandas as pd
from scipy.optimize import brentq
from models_v2.gl3v.gibrid.krug465_467 import expansion,allocate,optimum


def test_derivative():
    r = np.linspace(-.5,1,1000)
    y = (1+r)**-1
    t = expansion(r,y).sum(0)
    for c in (0.,.5,1.):
        def g(w):
            return (r*(y-1/(1+w*r))).sum()+5*(w-c)
        assert np.all(np.diff([g(w) for w in np.linspace(0,1,51)])>0)
        got = optimum(t[:,None],5,c)[0]
        expected = 0 if g(0)>=0 else 1 if g(1)<=0 else brentq(g,0,1,xtol=1.e-15)
        assert abs(got-expected)<1.e-14


def test_maturity():
    dates = pd.date_range('2014-01-01',periods=7)
    p = pd.DataFrame(dict(date=dates,tp=dates+pd.Timedelta(days=1),ticker='A',
                          rv=[100.,1,1,1,1,1,1],H152_P22=1.))
    f = np.full(7,2.)
    m,a,v = allocate(p,f,5)
    assert list(v[:3])==[1,1,2]
    p.loc[1:,'rv'] = 1000
    for lhs,rhs in zip((m,a,v),allocate(p,f,5)):
        np.testing.assert_array_equal(lhs[:3],rhs[:3])
    assert not allocate(p,np.full(7,.5),5)[1].any()
