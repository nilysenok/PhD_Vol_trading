import krug554 as m
from krug554 import np,pd
from krug547 import derivatives
from test_krug545 import initialize,panel

def test_probability():
    rng=np.random.default_rng(42)
    a,b=rng.uniform(size=(2,7,50));a/=a.sum(1,keepdims=True);b/=b.sum(1,keepdims=True)
    ref=[sum(x[i]*y[j]-x[j]*y[i] for i in range(50) for j in range(i+1,50)) for x,y in zip(a,b)]
    for value in [m.precedence(a,b),-m.precedence(b,a),-m.precedence(a[:,::-1],b[:,::-1])]:
        np.testing.assert_allclose(value,ref,rtol=1.e-12,atol=1.e-14)
    np.testing.assert_array_equal(m.precedence(a,a),0)
    v=np.eye(50)
    assert m.precedence(v[:1],v[-1:])[0]==1
    assert np.isnan(m.summarize(a,a,b,b)).all()

def test_grid():
    time=pd.date_range('2015-03-01 10:00',periods=51,freq='10min')
    s=pd.Series(1.,index=time)
    assert len(m.grid(s))==1 and m.grid(s.drop(time[21])).empty
    s.iloc[-1]=0.;assert m.grid(s).empty

def fixtures(n):
    raw,p=panel(n)
    dates=pd.DatetimeIndex(raw.date.unique())
    rng=np.random.default_rng(51)
    return raw,p,{name:pd.DataFrame(rng.uniform(.9,1.1,(n,51)),index=dates) for name in m.TICKERS},pd.DataFrame(rng.uniform(.8,1.2,(n,51)),index=dates)

def test_market():
    raw,p,stocks,index=fixtures(30)
    a,b=m.TICKERS[:2];d=index.index[-1];prev=index.index[-2]
    first=m.histories(raw,stocks,index)
    assert np.isfinite(first[a][1][-1]).all()
    stocks[a].loc[d]*=np.linspace(.1,2,51)
    second=m.histories(raw,stocks,index)
    np.testing.assert_array_equal(first[a][1][-1,[1,6,8,10,11]],second[a][1][-1,[1,6,8,10,11]])
    assert np.isnan(m.histories(raw,stocks,index.drop(prev))[a][1][-1]).all()
    shortened=raw[~(raw.ticker.eq(a)&raw.date.eq(prev))]
    res=m.histories(shortened,stocks,index.drop(prev))
    assert np.isfinite(res[a][1][-1]).all() and np.isnan(res[b][1][-1]).all()
    stocks[b].loc[d,8]=np.nan
    assert np.isnan(m.histories(raw,stocks,index)[a][1][-1]).all()

def test_solver():
    rng=np.random.default_rng(58)
    X=rng.normal(size=(120,15));X[:,0]=1;X[:,-1]=0.
    w=np.ones(120);y=rng.exponential(size=120);u=rng.normal(size=15)/30
    g=derivatives(X,y,w,u)[1]
    numeric=[(derivatives(X,y,w,u+d)[0]-derivatives(X,y,w,u-d)[0])/2e-6 for d in 1e-6*np.eye(15)]
    np.testing.assert_allclose(g,numeric,atol=1e-7)
    for r in (y,np.zeros_like(y),1e4*y):
        b,pg=m.optimize(X,r,w);assert pg<1.e-9 and b[-1]==0. and np.max(abs(b))<=1

def test_full():
    raw,obs,stocks,index=fixtures(180);cut=index.index[165]
    def run(frame,bars,s,k):
        initialize(frame,bars)
        m.PROFILE[id(frame)]=m.histories(frame,s,k)
        q=m.attach(frame,m.control.features(frame,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        p=m.pairs(frame);model=m.fit(p,cut)
        a=m.decide(q,model);D=m.earlier.controls(q,m.earlier.legacy_fit(m.earlier.old.pairs(frame),cut))[1]
        np.testing.assert_array_equal(D,a[1])
        assert all(0<u[2]<1 for u in model[1].values()) and len(model[1])>0
        changed=p.copy();changed.loc[changed.tp.ge(cut),['rv','target_O','target_I']]=999.
        np.testing.assert_array_equal(a[0],m.decide(q,m.fit(changed,cut))[0])
        return a[0]
    x=run(raw,obs,stocks,index)
    trunc=raw[raw.date<cut].copy();o={n:{k:vals[:165] for k,vals in g.items()} for n,g in obs.items()}
    y=run(trunc,o,{name:a.iloc[:165] for name,a in stocks.items()},index.iloc[:165])
    np.testing.assert_array_equal(x,y)
