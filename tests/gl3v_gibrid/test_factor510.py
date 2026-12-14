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


def test_sign_break():
    from models_v2.gl3v.gibrid.krug510_512 import asymmetric
    a = np.ones((24,17))
    a[::2] *= -1
    a[:,0] = 1.
    np.testing.assert_allclose(asymmetric(a)[0],[0.,.5,1.])
    a[:,1:9] *= -1
    np.testing.assert_array_equal(asymmetric(a)[0],0.)
    assert asymmetric(a[:23]) is None
    x = asymmetric(np.random.default_rng(511).normal(size=(30,17)))
    assert np.all(x>=0) and np.all(x[:,0]+x[:,2]<=1)


def test_sign_cut():
    from models_v2.gl3v.gibrid.krug510_512 import asymmetric,sign_memory
    d = pd.date_range('2015-01-01',periods=255)
    b = pd.DataFrame(np.random.default_rng(511).normal(size=(255*24,17)),
        index=d.repeat(24)+pd.to_timedelta(np.tile(np.arange(24)*10,len(d)),unit='m'))
    p = pd.DataFrame(dict(date=d,ticker=0,rv=np.arange(255)+1.))
    def fit(b,a):
        return levels(p.iloc[:253],a,series(b,asymmetric),22,sign_memory)
    x,ok = fit(b,p)
    assert ok.sum()==1 and ok[-1]
    np.testing.assert_array_equal(fit(b[b.index<d[252]],p.iloc[:252])[0],x)
    b.loc[d[252]:] *= -7
    p.loc[252:,'rv'] *= 10
    np.testing.assert_array_equal(fit(b,p)[0],x)


def test_mechanism_ids(tmp_path):
    import pytest
    from models_v2.gl3v.gibrid.g006_guard import verify
    rule = tmp_path/'K514_krug511.md'
    rule.write_text('7. same')
    with pytest.raises(ValueError):
        verify(rule,511)
    rule.write_text(''.join(f'{i}. mechanism: a, b, c.\n' for i in range(1,25)))
    verify(rule,511)
    with pytest.raises(ValueError):
        verify(rule,512)


def test_time_projection():
    from models_v2.gl3v.gibrid.krug510_512 import intraday
    a = np.ones((24,17))
    d = pd.date_range('2016-01-01 12:10',periods=24,freq='10min')
    np.testing.assert_allclose(intraday(a,d)[0],[.5,.5,0.],atol=1.e-14)
    a[:,0] = 1/24
    a[0,0] -= 1
    np.testing.assert_allclose(intraday(a,d)[0,2],1.)
    t = pd.date_range('2016-01-01 10:00',periods=24,freq='20min')
    np.testing.assert_array_equal(intraday(a,t)[:,2],0.)
    a[:,1:9] *= -1
    np.testing.assert_array_equal(intraday(a,d)[0],0.)


def test_time_cut():
    from models_v2.gl3v.gibrid.krug510_512 import intraday,time_memory
    d = pd.date_range('2015-01-01',periods=255)
    b = pd.DataFrame(np.random.default_rng(512).normal(size=(255*24,17)),
        index=d.repeat(24)+pd.to_timedelta(np.tile(np.arange(24)*10+730,len(d)),unit='m'))
    p = pd.DataFrame(dict(date=d,ticker=0,rv=np.arange(255)+1.))
    def fit(b,a):
        return levels(p.iloc[:253],a,series(b,intraday),22,time_memory)
    x,ok = fit(b,p)
    assert ok.sum()==1 and ok[-1]
    np.testing.assert_array_equal(fit(b[b.index<d[252]],p.iloc[:252])[0],x)
    b.loc[d[252]:] *= -7
    p.loc[252:,'rv'] *= 10
    np.testing.assert_array_equal(fit(b,p)[0],x)
