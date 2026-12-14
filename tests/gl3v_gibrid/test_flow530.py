import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import flow530 as p


def test_transport():
    x = np.zeros((4,51))
    x[0,0] = x[1,-1] = x[2,-1] = 4
    x[3] = np.nan
    d = p.measures(x,x,np.ones_like(x))
    np.testing.assert_array_equal(d[:3,0],0.)
    np.testing.assert_array_equal(d[1:3,1],[1.,0.])
    assert np.isnan(d[3]).all()
    assert np.isnan(p.measures(x,np.zeros_like(x),x)[:,0]).all()


def test_gap():
    c = np.arange(51.)[None,:]+1
    v = np.ones_like(c)
    v[0,2] = 4
    c[0,2] = c[0,1]
    assert np.isclose(p.measures(v,c,c)[0,2],4/53-1/50)
    v[0,1] = np.nan
    assert p.measures(v,c,c)[0,2]==0.


def test_prefix():
    dates = pd.date_range('2015-03-01',periods=8)
    ticks = [d+pd.Timedelta(minutes=600+10*j) for d in dates for j in range(51)]
    a = pd.DataFrame(dict(timestamp=ticks,volume=np.arange(len(ticks))%8,open=1.,low=1.,
                          high=4.,close=1+np.arange(len(ticks))%3))
    early = a.timestamp<dates[4]
    b = p.daily(a,dates)
    assert np.isnan(b[0]).all() and np.isnan(b[1,1])
    np.testing.assert_array_equal(b[:5],p.daily(a[early],dates[:5]))
    np.testing.assert_array_equal(b[:5],p.daily(a.assign(volume=a.volume.where(early,6)),dates)[:5])
    np.testing.assert_allclose(b,p.daily(a.assign(volume=a.volume*10),dates),atol=1.e-14)
    missing = p.daily(a[a.timestamp.dt.normalize()!=dates[2]],dates)
    assert np.isnan(missing[3]).all() and np.isnan(missing[4,1])


def test_null():
    assert p.estimate(np.ones(40),np.ones(40),np.full(40,np.nan))==(0.,0.,0.,0.,0)
    assert p.estimate(np.ones(40),np.ones(40),np.ones(40))[3]==0
