import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug510_512 import exposure,levels,factor,series


def test_project():
    a = np.ones((24,17))
    assert exposure(a[:-1]) is None
    np.testing.assert_array_equal(exposure(a),1.)
    a[::2,0] = -1
    assert exposure(a)[0]==0.
    a[:,1:9] *= -1
    assert exposure(a)[0]==0.


def test_future():
    days = pd.date_range('2014-01-01',periods=254)
    times = days.repeat(24)+pd.to_timedelta(np.tile(np.arange(24)*10,len(days)),unit='m')
    b = pd.DataFrame(np.ones((len(times),17)),index=times)
    p = pd.DataFrame(dict(date=days,ticker=0,rv=3.))
    x,ok = levels(p,p,series(b,exposure),22,factor)
    assert ok.sum()==2
    np.testing.assert_allclose(x[ok],3.)
    b.loc[days[-1]:] = 0.
    p.loc[253,'rv'] = 9999.
    np.testing.assert_array_equal(x,levels(p,p,series(b,exposure),22,factor)[0])
