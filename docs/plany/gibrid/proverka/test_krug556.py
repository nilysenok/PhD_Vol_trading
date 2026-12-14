import krug556 as m
from krug556 import np,pd
from test_krug545 import initialize,panel
from test_krug554 import fixtures,test_solver
def test_break_and_n(monkeypatch):
    raw,p,stocks,index=fixtures(30)
    monkeypatch.setattr(m,'BAD',index.index[-1])
    x=m.histories(raw,stocks,index)
    for name in m.TICKERS:assert np.isfinite(x[name][1][-1]).all()==(name!='IRAO')
    monkeypatch.setattr(m.earlier,'legacy_fit',lambda q,cut:None)
    rng=np.random.default_rng(23);dates=index.index[:22]
    q=pd.DataFrame(rng.normal(size=(22,len(m.FEATURES))),columns=m.FEATURES)
    q=q.assign(h=1,ticker='AFLT',date=dates,d_profile=dates-pd.Timedelta(days=1),tp=dates+pd.Timedelta(days=1),rv=rng.exponential(size=22),B=1.)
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

def test_order():
    z=np.array([[1.,-1.]*25]*4)
    x=np.arange(200,dtype=float).reshape(4,50);x[1,10:20]=np.nan
    x[2,10:]=0.;z[3,10:]=-1.
    r,b,h,A=m.robust(z,x)
    assert r[2]==r[3]==0 and b[1]==.8
    for i in [0,1]:
        def direct(drop):
            ok=[j for j in range(50) if np.isfinite(x[i,j]) and j//10!=drop]
            u=np.maximum(0,z[i,ok]);v=x[i,ok]**2
            return sum(np.sign(k-j)*a*y for j,a in enumerate(u) for k,y in enumerate(v))/u.sum()/v.sum()
        assert abs(direct(-1)-A[i])<1e-14
        assert abs(r[i]-b[i]/(1+sum((direct(-1)-direct(k))**2 for k in range(5))))<1e-14

def test_cos():
    x=np.array([[1,2,np.nan],[0,0,1],[1,1,np.nan]])
    y=np.array([[-1,-2,3],[1,2,np.nan],[1,np.nan,2]])
    a=m.cosine(x,y)
    assert a[0]==-1 and np.isnan(a[1:]).all()
    assert m.cluster({k:np.full(44,k) for k in range(5)})=={3,4}
    assert not m.cluster({k:np.r_[np.full(22,k),np.full(23,-k)] for k in range(5)})
    assert not m.cluster({k:np.full(43,k) for k in range(5)})
    assert m.centers({},set())==(0.,0.,0.)
    assert m.centers(dict(a=.2),{'a'})==(.2,.2,.2)
    a,v,d=m.centers(dict(a=.4,b=.4,c=0.,d=0.,e=0.,f=0.),{'a','b'})
    assert abs(a-.2)<1e-15 and abs(v-.8/6)<1e-15 and abs(d-.12)<1e-15

def test_peers():
    raw,obs,stocks,index=fixtures(10)
    a,b=m.TICKERS[:2]
    d=index.index[-2]
    pre=m.histories(raw,stocks,index)
    changed=raw[~(raw.ticker.eq(b)&raw.date.gt(d))]
    for who in m.TICKERS:
        np.testing.assert_array_equal(m.histories(changed,stocks,index)[who][1][-2 if who!=b else -1],pre[who][1][-2])
    stocks[b].loc[d]=np.nan
    now=m.histories(raw,stocks,index)
    assert now[a][1][-2,19]==15/16
    np.testing.assert_array_equal(now[a][1][-2,:19],pre[a][1][-2,:19])
    stocks={t:(p if t==a else p*np.nan) for t,p in stocks.items()}
    row=m.histories(raw,stocks,index)[a][1][-2]
    assert row[19]==0 and row[40]==row[41]==0

def test_prior_and_rms():
    rng=np.random.default_rng(349)
    q=pd.DataFrame(rng.normal(size=(22,len(m.FEATURES))),columns=m.FEATURES)
    q=q.assign(B=1.,rv=rng.exponential(size=22),w0=1.)
    q.signal=0.
    (p,center,c,_,_),X,y=m.design_fit(q)
    assert c==0.
    for j in ('P5','P63','V63'):
        xx=m.subset(X,j,c);assert (xx[:,-1]==0).all()
        prior=np.zeros(xx.shape[1]);prior[-1]=.9
        b,pg=m.optimize(xx,y,np.ones(len(y)),prior)
        assert abs(b[-1]-.9)<1e-14 and pg<=1e-9
    q['order']=0.;assert m.design_fit(q)[0][2]==0
    q['order']=np.arange(22);q.signal=q.order*rng.random(22)
    (_,_,c,_,_),X,y=m.design_fit(q)
    np.testing.assert_allclose(np.linalg.norm(m.subset(X,'P5',c)[:,-1]),np.linalg.norm(m.subset(X,'V5',c)[:,-1]),rtol=1.e-14)
    v=m.design_fit(q.sample(frac=1,random_state=5))[0]
    np.testing.assert_allclose(c,v[2],rtol=1.e-14)
