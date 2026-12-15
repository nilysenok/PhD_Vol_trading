import krug559 as m
from krug559 import pd,np
import pytest,itertools
from test_krug558 import synthetic

def test_bars():
    stamps=pd.to_datetime(['2014-06-09','2014-06-10','2014-06-11','2014-06-11','2014-06-11','2014-06-12'])+pd.to_timedelta([0,0,0,10,20,0],unit='min')
    r=np.array([0.,.2,-.4,.15,-.1,0.])
    y=m.bar_summary(pd.DataFrame(dict(timestamp=stamps,close=np.exp(r.cumsum()))))
    assert y.S.iloc[1]==y.N.iloc[1]==y.O.iloc[1]==-1
    assert y.bv.iloc[1]==0. and y.y.iloc[1]==pytest.approx(.04)
    assert (y.iloc[[0,3]]==0).all().all()
    z=r[2:5]
    b=z**2-np.pi/4*abs(z)*(np.r_[0,abs(z[:-1])]+np.r_[abs(z[1:]),0])
    assert y.S.iloc[2]==pytest.approx(-np.dot(np.sign(z),b.clip(min=0))/b.clip(min=0).sum())
    assert y.y.iloc[2]-y.bv.iloc[2]==pytest.approx(b.sum())
    assert y.O.iloc[2]>0

def test_duration():
    for length in range(2,10):
        for k in range(1,length+1):
            values=[]
            for ids in itertools.combinations(range(length-1),k-1):
                row=np.zeros(length);row[list(ids)]=1;row[-1]=1
                values.append(np.cumprod(row[::-1]).sum())
            assert np.mean(values)==pytest.approx(length/(length+1-k))
    assert m.personal(np.ones((1,22)))['x22'][0]==0.
    z=np.r_[np.zeros(13),np.ones(8),0]
    assert m.personal(z[None,:])['x22'][0]==pytest.approx((22/9-1)/22)

def test_flow():
    w=np.array([[0.,0.,1.,1.],[1.,0.,0.,1.],[1.,1.,0.,0.]])
    out=m.turnover(w,np.isfinite(w),np.array([0.,1.]))
    for j in [0,1]:
        assert out['covneg'][j]==pytest.approx(-np.cov(w[j:j+2],ddof=0)[0,1])
    assert out['x63'][1]==0
    mask=np.zeros_like(w,dtype=bool);mask[:,0]=True
    assert m.turnover(w,mask,np.ones(2))['low'].sum()==2

def test_dates():
    p=synthetic();p.loc[p.index%2==0,'jump']=0.
    stocks={t:pd.DataFrame(dict(N=.2,S=.4,O=.3),index=b.date) for t,b in p.groupby('ticker')}
    cut=m.BAD+pd.Timedelta(days=1)
    def run(v):
        m.STATES[id(v)]=m.profile(v,stocks)
        q=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))
        return m.append(v,m.control.features(v,q))[list(m.COLS)]
    baseline=run(p)
    assert baseline.m.iloc[0]==15/16
    assert baseline.m.iloc[m.TICKERS.index('IRAO')]!=baseline.m.iloc[m.TICKERS.index('IRAO')]
    assert run(p[~(p.date.eq(m.BAD)&p.ticker.eq('HYDR'))]).m.iloc[0]==14/16
    new=p.copy();new.loc[new.date>=cut,['rv','jump']]=0
    pd.testing.assert_frame_equal(run(new),baseline,check_exact=True)
    pd.testing.assert_frame_equal(run(p[p.date<cut]),baseline,check_exact=True)
    q=p.copy();q.loc[q.ticker.eq(m.TICKERS[0]),'jump']=0.
    pd.testing.assert_series_equal(run(q).iloc[0][['u','v','covneg']],baseline.iloc[0][['u','v','covneg']])
    with pytest.raises(AssertionError):m.read_raw('2100-01-01')

def test_fit(monkeypatch):
    y=pd.DataFrame(dict(date=pd.bdate_range(m.START,periods=25),h=1,ticker='AFLT',B=1.,rv=0.,target_jump=0.))
    y['tp']=y.date.shift(-1)
    for f in m.COLS:y[f]=1.
    monkeypatch.setattr(m.earlier,'legacy_fit',lambda p,cut:None)
    monkeypatch.setattr(m.earlier,'controls',lambda q,legacy:(None,np.ones(len(q))))
    cold=m.fit(y,y.tp.iloc[21])
    assert np.all(m.decide(y,cold)[0]==1.)
    hot=m.fit(y,y.tp.iloc[22])
    a=m.decide(y,hot)
    assert np.all(a[0]==.5) and np.all(a[2]==.5)
    y.rv=1.;y.target_jump=1.
    assert not m.decide(y,m.fit(y,y.tp.iloc[22]))[5].any()
    y.loc[1:5,'target_jump']=0.
    y.loc[3,'rv']=0.
    y.x22=np.arange(len(y))
    first=m.decide(y,m.fit(y,y.tp.iloc[22]))[0]
    y.loc[22:,'rv']=1000.
    np.testing.assert_array_equal(first,m.decide(y,m.fit(y,y.tp.iloc[22]))[0])
    x=np.arange(100,dtype=float).reshape(25,4);x[:,0]=3.
    y=np.cos(x[:,1]);p,b,err=m.solve(x,y);X,_=m.design(x,p)
    ref=np.linalg.lstsq(np.vstack([X,np.sqrt(22)*np.eye(4)]),np.r_[y,np.zeros(4)],rcond=None)[0]
    np.testing.assert_allclose(b,ref,atol=1.e-14)
    x[:,0]=100.
    assert (m.design(x,p)[0][:,0]==0).all()
