import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug378_380 import support


@pytest.mark.parametrize('common',[False,True])
def test_direct(common):
    dates = pd.date_range('2015-03-01',periods=9)
    p = pd.DataFrame(dict(date=dates.repeat(2),ticker=['A','B']*9,H152_P22=1.))
    p['tp'] = p.date+pd.Timedelta(days=2)
    p['rv'] = 1.5 if common else .5+np.arange(18)/10
    x = np.ones((18,3)) if common else np.random.default_rng(42).normal(size=(18,3))
    alt = p.copy()
    alt.loc[p.tp>=dates[-1],'rv']=15
    for (k,b,o),(_,b2,_) in zip(support(p,x),support(alt,x)):
        np.testing.assert_array_equal(b,b2)
        assert not o['u'][:6].any()
        for i in [6,12,17]:
            prior = p.tp<p.date[i]
            own = prior&(p.ticker==p.ticker[i])
            r = np.linalg.solve(k*np.eye(3)+x[own].T@x[own],x[i])
            a = np.linalg.solve(17*np.eye(3)+x[prior].T@x[prior],r*k)
            v = x*(p.rv.to_numpy()-1)[:,None]
            q = np.array([a@v[p.tp==s].sum(0)+r@v[own&(p.tp==s)].sum(0)
                          for s in p.tp[prior].unique()])
            np.testing.assert_allclose(q.sum(),o['z'][i],atol=1.e-14)
            np.testing.assert_allclose(q@q,sum(o[j][i] for j in ('vg','vl','vc')),atol=1.e-14)
            if common:
                assert o['vc'][i]>0
                assert o['u'][i]==pytest.approx(len(q)/(len(q)+1))


def test_cancellation():
    p = pd.DataFrame(dict(date=pd.to_datetime(['2018-01-01']*2+['2018-01-04']),
                          ticker=['A','B','A'],H152_P22=1.,rv=[1.1,.521,1.]))
    p['tp'] = p.date+pd.Timedelta(days=1)
    x = np.zeros((3,3))
    x[:,0]=1.
    k,b,o = next(support(p,x,stable=True))
    assert k==5
    assert o['u'][2]==.5
