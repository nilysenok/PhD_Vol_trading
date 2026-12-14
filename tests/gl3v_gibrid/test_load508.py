import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.load508 import factors,scale
from models_v2.gl3v.gibrid.krug507_509 import kernel


def test_constant_exposure():
    m = np.arange(1.,253.)[None,:]
    w = kernel(22)
    v = scale(2*m,m,w)
    np.testing.assert_allclose(v,[[2*(m*w).sum(),2*m.mean(),2*(m*w).sum()]])


def test_matrix():
    dates = pd.date_range('2014-01-01',periods=255)
    a = pd.MultiIndex.from_product([dates,range(1,18)],names=['date','ticker']).to_frame(index=False)
    a['rv'] = a.ticker.astype(float)
    a.loc[0,'rv'] = 0.
    p = pd.DataFrame(dict(date=dates[-3:],ticker=17))
    x,ok = factors(p,a,kernel(5))
    assert list(ok)==[False,True,True]
    np.testing.assert_allclose(x[1:],17.)
    a.loc[a.date>=dates[-2],'rv'] = 100.
    np.testing.assert_array_equal(x[1],factors(p,a,kernel(5))[0][1])
    with pytest.raises(ValueError):
        factors(p,a[a.ticker<17],kernel(5))


def test_other_median():
    dates = pd.date_range('2014-01-01',periods=253)
    a = pd.MultiIndex.from_product([dates,range(1,18)],names=['date','ticker']).to_frame(index=False)
    a['rv'] = a.ticker.astype(float)
    a.loc[(a.date==dates[-2])&(a.ticker==17),'rv'] = 1.
    x,_ = factors(pd.DataFrame(dict(date=dates[-1:],ticker=17)),a,kernel(1))
    assert x[0,0]==pytest.approx((251*17+1)/252)
