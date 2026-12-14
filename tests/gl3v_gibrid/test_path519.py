import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid import krug519_521 as m


def bars(dates):
    return pd.DataFrame(dict(timestamp=[d+pd.Timedelta(minutes=j)
        for d in dates for j in range(600,1101,10)],close=10.,volume=1.))


def test_grid():
    days = pd.date_range('2014-06-02',periods=26)
    p = bars(days)
    p.loc[51*23,'volume'] = 52
    p.loc[1,'close'] = -1
    u = m.profile(p,days)
    assert u[:23].isna().all()
    assert abs(u.iloc[23]-50/204)<1e-14
    assert u.iloc[24]>0
    assert np.isnan(m.profile(p.drop(index=51*23),days).iloc[23])
    with pytest.raises(ValueError):
        m.profile(pd.concat([p,p]),days)
    pd.testing.assert_series_equal(u,m.profile(p.assign(close=p.close*10),days))


def test_jackknife():
    rg = np.random.default_rng(42)
    a = pd.DataFrame(dict(X=rg.normal(size=100),y=rg.lognormal(size=100),quarter=np.arange(100)//25))
    coefs = []
    for j in range(4):
        b = a[a.quarter!=j]
        coefs.append((np.corrcoef(b.X,np.log(b.y))[0,1]*len(b)+22*.1)/(len(b)+22))
    assert abs(m.sensitivity(a,.1)-np.sqrt(3*np.var(coefs)))<1.e-14
    assert np.isnan(m.sensitivity(a[:50],.1))
    assert np.isnan(m.sensitivity(a.assign(X=1.),.1))
    f = m.features(pd.DataFrame(dict(offset=[0.,-2000.,2000.],arrival=1.,dist=2.)),1.)
    np.testing.assert_allclose(f[5],[0.,2000.-np.log(2),2000.-np.log(2)])


def test_asof():
    dates = pd.date_range('2014-06-01',periods=260)
    cut = dates[240]
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),dates],names=m.KEY).to_frame(index=False)
    rg = np.random.default_rng(519)
    a['rv'] = rg.lognormal(size=len(a))
    a = a.drop(index=51)
    p = bars(dates)
    p['volume'] = rg.lognormal(size=len(p))
    def run(x,b):
        data = m.dataset(x,x.date.max(),lambda name,end:b)
        query = data[0].loc[data[0].date.eq(cut)]
        assert len(query)==17 and query.dist.notna().all()
        assert (data[1].tp>data[1].date).all()
        model = m.fit(data,cut)
        return pd.concat([m.adjust(query,h,model)[0].set_axis(query.ticker) for h in m.HS])
    before = run(a,p)
    assert (before[5]!=before[0]).any() and (before[63]!=before[0]).any()
    for after in (run(a[a.date<=cut],p[p.timestamp<cut]),
                  run(a.assign(rv=a.rv.where(a.date<cut,0)),p.assign(volume=p.volume.where(p.timestamp<cut,0)))):
        pd.testing.assert_frame_equal(before,after,check_exact=True)
