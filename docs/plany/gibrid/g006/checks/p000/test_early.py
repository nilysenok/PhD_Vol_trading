import early as e
import pandas as pd
import numpy as np
import pytest


def test_lag():
    ds=pd.to_datetime(['2015-12-29','2015-12-31','2016-01-03','2016-01-04','2016-01-08'])
    p=pd.DataFrame(dict(date=ds,rv=[1,2,3,0,4]))
    y=e.log(e.cut(p,'B').rv)
    np.testing.assert_array_equal(e.shift(y,1),[np.nan,np.log(3),np.nan])
    assert np.isnan(e.shift(y,1)+y).all()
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


def test_parquet():
    import inputs
    from tempfile import TemporaryDirectory
    days=pd.to_datetime(['2013-12-30','2014-01-01','2014-01-04','2015-12-31','2016-01-01','2018-01-03','2019-01-01'])
    p=pd.DataFrame(dict(ticker=e.TICKERS[0],date=days,rv=[1,3,0,9,10,11,45]))
    with TemporaryDirectory(dir=e.HERE) as t:
        path=e.Path(t)/'artificial.parquet'
        def get(a):
            a.to_parquet(path,index=False)
            return inputs.read(path,'A','date','ticker date rv')
        q=get(p)
        assert inputs.support(q,1)==(3,2,1)
        assert inputs.support(q,5)==(3,0,0)
        pd.testing.assert_frame_equal(q,get(p[:4]))
        p.loc[4:,'rv']=1.e12
        pd.testing.assert_frame_equal(q,get(p))
        with pytest.raises(AssertionError):
            get(pd.concat([p,p]))


def test_liquidity():
    z=makebars()
    z['volume']=0
    q=e.candles(z).iloc[0]
    assert np.isnan(q.open_u) and np.isnan(q.hhi) and np.isfinite(q.close_r)
    z.loc[0,'close']=10.
    assert e.candles(z).empty


def test_unavailable():
    from tempfile import TemporaryDirectory
    from compare import match
    p=pd.DataFrame(dict(group=['unknown','market'],estimate=[np.nan,1.],reason=['missing','']))
    with TemporaryDirectory(dir=e.HERE) as t:
        path=e.Path(t)/'artificial.csv'
        p.to_csv(path,index=False)
        assert match(path,p,'group',{'estimate':1.e-12})['rows']==2
        for wrong in [p.fillna(0),p.iloc[:1],p.iloc[[0,0]],p.replace('missing','present')]:
            with pytest.raises(AssertionError):
                match(path,wrong,'group',{'estimate':1.e-12})


def test_day_panel():
    days=[]
    for i in range(10):
        p=makebars().iloc[i:]
        p=p.assign(timestamp=p.timestamp+pd.Timedelta(days=i))
        p['volume']=np.arange(len(p))*i
        p['close']=1.+np.arange(len(p))/100
        days.append(p)
    raw=pd.concat(days)
    pd.testing.assert_frame_equal(e.candles(raw),e.day_panel(raw))


def test_maturity():
    import inputs
    rng=np.random.default_rng(42)
    d=pd.DataFrame(dict(date=pd.bdate_range('2014-06-09',periods=210),rv=rng.lognormal(size=210)))
    d.loc[[0,8,178],'rv']=0
    for h in (1,5,22):
        n,p,valid=inputs.support(d,h)
        pairs=list(zip(d.date,d.date[h:]))
        assert p==len(pairs)
        assert valid==sum(d.rv[d.date==t].item()>0 for _,t in pairs)
        y=e.log(d.rv)
        idx=e.indices(n,rng)
        est=e.fit(e.shift(y,h),y,idx)
        for i in [0,1,10,499]:
            z=np.array([(y[k-h],y[k]) for k in idx[i] if k>=h and np.isfinite(y[k-h]+y[k])])
            assert len(z)==est[0][i]
            assert np.corrcoef(z.T)[0,1]==pytest.approx(est[3][i])
            assert np.linalg.lstsq(np.c_[np.ones(len(z)),z[:,0]],z[:,1],rcond=None)[0][1]==pytest.approx(est[2][i])


def test_synthetic_profile():
    from reconstruct import capture,daily,intraday
    def raw(block):
        d=pd.date_range(e.BOUNDS[block][0],periods=10)
        df=pd.MultiIndex.from_product([e.TICKERS,d],names=['ticker','date']).to_frame(index=False)
        df=df.assign(rv=1.,jump=.7,rsv_neg=.5)
        df.loc[1,['rv','jump','rsv_neg']]=0
        return df
    def tape(block,ticker):
        b=makebars()
        return b.assign(timestamp=b.timestamp+(pd.Timestamp(e.BOUNDS[block][0])-b.timestamp[0].normalize()))
    a=capture(raw,tape)
    assert a['PROFILE'].estimate.isna().all()
    assert a['PROFILE'].reason.eq('min_history').all()
    assert a['TASK_SUPPORT'].groupby('block').size().eq(51).all()
    assert a['TASK_SUPPORT'].n_target_zero.sum()==4
    assert a['MARKET_VALUES'].groupby('block').size().eq(9*17).all()
    assert a['INPUT_AUDIT'].sha256_normalized.str.len().eq(64).all()
    q=raw('B')
    q.loc[2,'jump']=2.
    with pytest.raises(AssertionError):
        daily(q)
    b=makebars()
    b.loc[0,'close']=100.
    with pytest.raises(AssertionError):
        intraday(b)


def test_tiny():
    from reconstruct import intraday
    d=makebars()
    d['close']=1.
    d.loc[0,'close']=1.5
    d.loc[1,'open']=1.5
    assert intraday(d).window_body.iloc[0]==0.
    d.loc[7,'close']=np.nextafter(1.,0.)
    assert intraday(d).window_negative.iloc[0]==1.
    d.loc[7,'close']=np.nextafter(1.,2.)
    assert intraday(d).window_negative.iloc[0]==0.


def test_full_fields():
    from reconstruct import profile,daily
    x=pd.DataFrame(dict(date=pd.bdate_range('2014-06-10',periods=240),rv=1.,jump=0.,rsv_neg=.5))
    d=daily(x)
    idx=e.indices(len(x),np.random.default_rng(42))
    a={r['field']:r for r in profile('RV',e.TICKERS[0],'A',d,idx)}
    assert a['ar1_intercept']['reason']=='zero_variance'
    assert a['jump_frequency_positive']['estimate']==0
    assert a['jump_mean_positive']['n']==0
    assert a['jump_mean_positive']['ci_reason']=='point_undefined'
    assert a['rsvneg_median_share']['ci_low']==.5
    x.loc[0,'rv']=0
    t=daily(x)
    assert t.jump_positive.iloc[0]==0 and np.isnan(t.jump_half.iloc[0])
    assert np.isnan(t.logrv.iloc[0]) and np.isnan(t.lag1.iloc[1])
