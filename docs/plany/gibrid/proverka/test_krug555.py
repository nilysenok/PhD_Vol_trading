import krug555 as m
from krug555 import np,pd
from test_krug545 import initialize,panel
from test_krug554 import fixtures,test_solver

def test_double():
    rng=np.random.default_rng(42)
    a,b=rng.uniform(size=(2,7,50));a/=a.sum(1,keepdims=True);b/=b.sum(1,keepdims=True)
    ref=[sum(x[i]*y[j]*(j-i)*abs(j-i)/2500 for i in range(50) for j in range(50)) for x,y in zip(a,b)]
    for value in [m.long_gap(a,b),-m.long_gap(b,a),-m.long_gap(a[:,::-1],b[:,::-1])]:
        np.testing.assert_allclose(value,ref,rtol=1.e-12,atol=1.e-14)
    v=np.eye(50)
    assert m.precedence(v[:1],v[-1:])[0]==1
    assert np.isclose(m.long_gap(v[:1],v[-1:])[0],(49/50)**2)

def test_price_gaps():
    time=pd.date_range('2015-03-01 10:00',periods=51,freq='10min')
    s=pd.Series(np.arange(1.,52.),index=time)
    g=m.grid(s.drop(time[21]),False)
    assert g.shape==(1,51)
    x=np.diff(np.log(g.to_numpy()),axis=1)
    z=np.arange(50)[None,:]-18.
    assert np.array_equal(np.flatnonzero(~np.isfinite(x)),[20,21])
    f=m.summarize(z,z,x)[0]
    assert f[3]==48/50 and np.isclose(f[4],(np.sum(m.T)-m.T[20]-m.T[21])/48)
    assert f[12]==0 and f[13]==0 and f[-1]==0
    assert m.summarize(z,z,-x)[0,12]==1 and m.summarize(z,z,-x)[0,-1]==0
    g=m.grid(s.iloc[1:],False);assert np.isfinite(np.diff(g.to_numpy(),axis=1)).sum()==49
    g=m.grid(s.iloc[::2],False);assert not np.isfinite(np.diff(g.to_numpy(),axis=1)).any()
    assert np.isnan(m.summarize(z,z,np.zeros_like(z))).all()
    assert np.isnan(m.summarize(z,np.zeros_like(z),x)).all()
    assert np.isnan(m.summarize(z,z,np.diff(g.to_numpy(),axis=1))).all()

def test_direction():
    x=np.array([[-3.,2.,-5.,6.]+[0.]*46])
    z=np.array([[2.,-1.,-2.,1.]+[0.]*46])
    f=m.summarize(z,z,x)[0]
    q=x*x/(x*x).sum()
    pi=q[x<0].sum()
    assert pi==f[12]
    up=q*(x>0)/(1-pi);dn=q*(x<0)/pi
    Z=np.maximum(z,0)/3
    assert np.isclose(f[-2],(pi*(1-pi)*(m.precedence(Z,dn)-m.precedence(Z,up))).item())
    assert np.isclose(f[-1],f[-2])
    np.testing.assert_allclose(m.summarize(z,z,-x)[0,-2:],-f[-2:],atol=1e-14)
    assert np.isclose(np.sum(dn*pi-q*pi),0.)

def test_own():
    raw,p,stocks,index=fixtures(30)
    a,b=m.TICKERS[:2];d=index.index[-1];prev=index.index[-2]
    first=m.histories(raw,stocks,index)
    assert np.isfinite(first[a][1][-1]).all()
    stocks[b].loc[d,8]=np.nan
    second=m.histories(raw,stocks,index)
    np.testing.assert_array_equal(first[a][1],second[a][1])
    assert second[b][1][-1,3]==48/50
    for missing in [d,prev]:assert np.isnan(m.histories(raw,stocks,index.drop(missing))[a][1][-1]).all()
    shortened=raw[~(raw.ticker.eq(a)&raw.date.eq(prev))]
    res=m.histories(shortened,stocks,index.drop(prev))
    assert np.isfinite(res[a][1][-1]).all() and np.isnan(res[b][1][-1]).all()
    prices={name:frame*1.e3 for name,frame in stocks.items()}
    scaled=m.histories(raw,prices,index*20)
    np.testing.assert_allclose(second[a][1],scaled[a][1],rtol=1e-12,atol=1e-14)

def test_break_and_n(monkeypatch):
    raw,p,stocks,index=fixtures(30)
    monkeypatch.setattr(m,'BAD',index.index[-1])
    x=m.histories(raw,stocks,index)
    for name in m.TICKERS:assert np.isfinite(x[name][1][-1]).all()==(name!='IRAO')
    monkeypatch.setattr(m.earlier,'legacy_fit',lambda q,cut:None)
    rng=np.random.default_rng(23);dates=index.index[:22]
    q=pd.DataFrame(rng.normal(size=(22,len(m.FEATURES))),columns=m.FEATURES)
    q=q.assign(h=1,ticker='AFLT',date=dates,tp=dates+pd.Timedelta(days=1),rv=rng.exponential(size=22),B=1.)
    assert not m.fit(q.iloc[:21],index.index[-1])[1]
    model=m.fit(q,index.index[-1]);assert len(model[1])==1
    again=m.fit(q,index.index[-1])
    for key in m.PLANS:np.testing.assert_array_equal(model[1][1,'AFLT'][3][key],again[1][1,'AFLT'][3][key])
def test_full():
    raw,obs,stocks,index=fixtures(180);cut=index.index[165]
    def run(frame,bars,s,k):
        initialize(frame,bars)
        m.PROFILE[id(frame)]=m.histories(frame,s,k)
        q=m.attach(frame,m.control.features(frame,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        p=m.pairs(frame);model=m.fit(p,cut)
        a=m.decide(q,model);D=m.earlier.controls(q,m.earlier.legacy_fit(m.earlier.old.pairs(frame),cut))[1]
        np.testing.assert_array_equal(D,a[1])
        assert len(model[1])>0
        changed=p.copy();changed.loc[changed.tp.ge(cut),['rv','target_O','target_I']]=999.
        np.testing.assert_array_equal(a[0],m.decide(q,m.fit(changed,cut))[0])
        return a[0]
    x=run(raw,obs,stocks,index)
    trunc=raw[raw.date<cut].copy();o={n:{k:vals[:165] for k,vals in g.items()} for n,g in obs.items()}
    y=run(trunc,o,{name:a.iloc[:165] for name,a in stocks.items()},index.iloc[:165])
    np.testing.assert_array_equal(x,y)
