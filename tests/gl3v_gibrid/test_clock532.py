import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import clock532 as m


def test_reversal():
    v = np.ones((4,51))
    v[1,0] = 40
    z = m.signed(v)
    np.testing.assert_allclose(z[2],-z[3])
    np.testing.assert_allclose(z,m.signed(v*np.arange(1,5)[:,None]))
    v[0,:30] = np.nan
    assert np.isnan(m.signed(v)[2]).all()


def test_leave_out():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(11,17,50))
    a = rng.integers(0,2,size=(11,17))
    consecutive = np.ones(11,bool)
    consecutive[1] = False
    r = m.network(z,a,consecutive)
    assert (r[:2,:,2]==0).all()
    z[:,1] = 50
    a[:,1] = 0
    np.testing.assert_allclose(m.network(z,a,consecutive)[:,1,:2],r[:,1,:2],atol=1.e-14)


def test_lag():
    z = np.random.default_rng(11).normal(size=(33,17,50))
    sig = z.mean(2)
    out = m.network(z,sig>0,np.ones(len(z),bool))
    for i in [0,5,16]:
        others = np.delete(sig,i,axis=1)
        v = others-others.mean(1,keepdims=True)
        y = sig[:,i]-others.mean(1)
        weights = (v[:-1]*y[1:,None]).sum(0)/(22+(v[:-1]**2).sum(0))
        assert np.isclose(out[-1,i,2],sum(weights*v[-1])/(1+abs(weights).sum()))


def test_calendar():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=115)],names=m.KEY).to_frame(index=False)
    g = np.random.default_rng(112).normal(size=(len(x),50))
    x['transport'] = abs(g).mean(1)
    v = m.match(x,g)
    cut = x.date<=x.date.iloc[64]
    np.testing.assert_allclose(m.match(x[cut].reset_index(drop=True),g[cut]),v[cut])
    g[~cut] *= 3
    x['transport'] = abs(g).mean(1)
    np.testing.assert_allclose(m.match(x,g)[cut],v[cut])
    keep = x.index!=40
    w = m.match(x[keep].reset_index(drop=True),g[keep])
    assert np.isnan(w[x.date[keep].isin(x.date[40:43])]).all()
