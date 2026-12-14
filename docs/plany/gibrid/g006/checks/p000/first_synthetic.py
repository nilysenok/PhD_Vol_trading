import early as e
import pandas as pd
import numpy as np
import pytest


def test_lag():
    ds=pd.to_datetime(['2015-12-29','2015-12-31','2016-01-03','2016-01-04','2016-01-08'])
    p=pd.DataFrame(dict(date=ds,rv=[1,2,3,0,4]))
    y=e.log(e.cut(p,'B').rv)
    assert np.isnan(e.shift(y,1)).all()
    assert e.shift(y,2)[2]==pytest.approx(np.log(3))
    assert np.isnan(e.shift(y,5)).all()


def test_markets():
    dates=pd.date_range('2015-01-01',periods=3)
    p=pd.MultiIndex.from_product([dates,e.TICKERS],names=['date','ticker']).to_frame(index=False)
    p['rv']=np.tile(np.arange(1.,18.),3)
    p.loc[17,'rv']=0
    idx,y=e.market(p)
    assert idx.tolist()==[dates[0],dates[2]]
    np.testing.assert_allclose(e.other(y,0),.5*(np.log(9)+np.log(10)))
    p.loc[0,'rv']=9999.
    np.testing.assert_array_equal(e.other(e.market(p)[1],0),e.other(y,0))


def test_blocks():
    v=e.indices(48,np.random.Generator(np.random.PCG64(600000)))
    a=np.random.Generator(np.random.PCG64(600000)).integers(0,27,(499,3))
    np.testing.assert_array_equal(v[1:],(a[:,:,None]+np.arange(22)).reshape(499,-1)[:,:48])
    assert np.max(v)==47
    assert e.indices(21,np.random.default_rng()).shape==(1,21)


def test_high():
    x=np.arange(128,dtype=float)
    y=2+x*.5
    k=e.indices(128,np.random.default_rng(42))
    n,a,b,r,h=e.fit(x,y,k)
    for t,v in [(a,2.),(b,.5),(r,1.),(h,1.)]:
        np.testing.assert_allclose(t,v)
    for u in [-1,0,1,1.1]:
        assert np.isnan(e.fit(x,u*x,k)[-1][0])
    assert np.isnan(e.fit(np.ones(128),y,k)[2]).all()
    assert np.isnan(e.fit(x,y,k[:,:125])[2]).all()


def test_short():
    x=np.arange(100.,dtype=float)
    idx=e.indices(100,np.random.default_rng(23))
    n,t=e.point(x,idx,'mad')
    assert e.stats(n,t)[:3]==(100,25.,499)
    assert np.isnan(e.point(x,idx[:,:21],'median')[1]).all()
    t[250:]=np.nan
    assert np.isnan(e.stats(n,t)[3])


def makebars():
    times=pd.date_range('2017-01-01 10:00',periods=51,freq='10min')
    return pd.DataFrame(dict(timestamp=times,open=1.,close=2.,low=.9,high=2.,volume=1.))


def test_clock():
    d=makebars()
    z=e.candles(d).iloc[0]
    assert z.hhi==pytest.approx(1/51)
    for c in ['open_u','open_r','close_u','close_r']:
        assert z[c]==pytest.approx(6/51)
    q=e.candles(d.drop(index=0)).iloc[0]
    assert np.isnan(q.open_u) and q.close_u==pytest.approx(6/50)
    assert np.isnan(e.candles(d.drop(index=50)).iloc[0].close_r)
    assert e.candles(d.iloc[:23]).empty
    with pytest.raises(ValueError):
        e.candles(pd.concat([d,d]))


def test_future():
    days=pd.bdate_range('2015-01-01',periods=300)
    p=pd.DataFrame(dict(date=days,rv=np.arange(1.,301.)))
    def assess(q):
        y=e.log(e.cut(q,'A').rv)
        rng=np.random.default_rng(23)
        idx=e.indices(len(y),rng)
        return [e.fit(e.shift(y,h),y,idx) for h in [1,5,22]]
    out=assess(p)
    truncated=p[p.date.lt('2016-01-01')]
    p.loc[p.date.ge('2016-01-01'),'rv']=1.e12
    np.testing.assert_array_equal(out,assess(truncated))
    np.testing.assert_array_equal(out,assess(p))
    assert [r[0][0] for r in out]==[len(truncated)-h for h in [1,5,22]]
