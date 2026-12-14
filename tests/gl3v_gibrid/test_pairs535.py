import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import pairs535 as m


def test_replicated():
    a = np.array([3,5,0,-1,-3])
    b = np.array([4,-2,1,-2,0])
    np.testing.assert_array_equal(m.replicated(a,b),[3,0,0,-1,0])


def test_partial_support_and_own_exclusion():
    axis = pd.date_range('2014-01-03',periods=3)
    a = np.full((3,17),np.nan)
    a[1,:4] = [.5,1.,-1.,0.]
    e = np.zeros_like(a,dtype=int)
    e[1,3] = -1
    v = m.network(a,e,np.zeros_like(a),axis)
    np.testing.assert_array_equal(v[1,0],[2/16,1,0,0])
    assert np.isnan(v[1,3:]).all()
    e[1,2] = 1
    assert np.isnan(m.network(a,e,np.zeros_like(a),axis)).all()


def test_asof_and_lagged_club():
    x = pd.MultiIndex.from_product([range(17),pd.date_range('2015-01-01',periods=90)],
                                   names=['ticker','date']).to_frame(index=False)
    t = x.date[80]
    rng = np.random.default_rng(535)
    g = rng.normal(size=(len(x),50))
    sign = np.sign(rng.normal(size=len(x)))
    q = x[x.date==t]
    y = m.pairs(x,g,sign,q)
    assert np.isfinite(y).all() and (abs(y[:,3])>1.e-12).any()
    keep = x.date<t
    np.testing.assert_array_equal(m.pairs(x[keep],g[keep],sign[keep],q),y)
    g[~keep] = np.nan
    sign[x.date>=x.date[79]] *= -1
    np.testing.assert_array_equal(m.pairs(x,g,sign,q),y)
    g[x.date.eq(x.date[79])&x.ticker.eq(3)] = np.nan
    reduced = m.pairs(x,g,sign,q)
    assert np.isnan(reduced[3]).all() and reduced[0,0]==15/16


def test_price_start():
    sign = np.array([[1.,-1.,1.,-1.],[1,1,1,1]])
    assert m.club(sign)[0].max()==0.
    np.testing.assert_array_equal(m.club(sign)[1,0],[1/23,0,1/23,0])
