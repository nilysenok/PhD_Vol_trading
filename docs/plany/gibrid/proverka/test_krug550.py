import krug550 as m
from krug550 import np,pd
from test_krug549 import train_sample,raw_sample

def test_q():
    s=pd.DataFrame(dict(ticker=m.LEX[:2]*2,tp=[1,1,2,2],f0=[1.,3.,1.,1.],f1=[.1,.2,.3,.4],f2=[.5,.4,.7,.5],rv=[3.,2.,0.,0.]))
    a=m.risks(s)
    np.testing.assert_allclose(a[:,2],m.risks(s.assign(rv=s.rv*50))[:,2])
    np.testing.assert_allclose(a[2:,2],a[2:,1])
    solo=m.risks(s.iloc[[0]])
    np.testing.assert_array_equal(solo[:,1],solo[:,2])
    assert np.isfinite(a).all() and np.all(a[:,:,0]==0)
    assert np.all(m.assign(s.iloc[[0]])[0][1:]==0)

def test_transfer(monkeypatch):
    monkeypatch.setattr(m.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    q=train_sample().iloc[:2].copy()
    q.ticker=m.LEX[0];q.X2=[3.,1.]
    x=np.zeros((17,3),int);n=np.full((3,17),30)
    model=(None,n,n,np.ones((3,17,3)),{1:(x,np.zeros(3,int))})
    V=m.decide(q,model)[0]
    np.testing.assert_array_equal(V[:,0],[2.,2.])
    np.testing.assert_array_equal(V[:,1],[1.5,1.])
    assert all(v['changed_rows']==v['changed_names']==0 for v in m.shifts(q,model,'mock'))
    x[1]=1;model[3][0,1]=99
    rows=list(m.shifts(q,model,'mock'))
    assert rows[0]['changed_names']==2 and rows[0]['changed_rows']==2
    assert np.isclose(rows[0]['m17'],m.loss(q.rv.to_numpy(),1.5).mean())
    assert rows[3]['changed_rows']==0
    q.X2=np.nan
    assert np.all(m.decide(q,model)[0]==1)

def test_maturity(monkeypatch):
    monkeypatch.setattr(m.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    p=train_sample();cut=pd.Timestamp('2016-01-01')
    p['h']=22;p.tp=p.date+pd.Timedelta(days=22)
    tau=cut-pd.Timedelta(days=126)
    p.loc[p.date.ge(tau)&p.tp.lt(cut),'rv']=0
    old=m.fit(p,cut)
    assert old[2][2,0]==(p.date.ge(tau)&p.tp.lt(cut)).sum()
    new=p.copy();new.loc[new.tp.ge(cut)|(new.date.lt(tau)&new.tp.ge(tau)),'rv']=1e7
    for f in [m.fit(new,cut),m.fit(p[p.tp<cut],cut)]:
        for i in [1,2,3]:np.testing.assert_array_equal(old[i],f[i])
        np.testing.assert_array_equal(m.predict(p,old)[0],m.predict(p,f)[0])
    assert m.first_min([1e-13,1,0])==0

def test_whole_chain():
    from test_krug545 import initialize,panel
    import krug549
    raw,obs=panel(360)
    cut=raw.date.unique()[326]
    def run(frame,bars):
        initialize(frame,bars)
        m.PROFILES[id(frame)]=m.profile_series(frame)
        request=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=22))
        query=m.attach(frame,m.control.features(frame,request))
        p=m.pairs(frame);model=m.fit(p,cut)
        v=m.decide(query,model)
        old=krug549.decide(query,krug549.fit(p,cut))
        np.testing.assert_array_equal(v[1],old[1])
        np.testing.assert_array_equal(v[4],old[4])
        return v[:4]
    expected=run(raw,obs)
    truncated=raw[raw.date<cut].copy()
    pp={n:{k:vals[:326] for k,vals in g.items()} for n,g in obs.items()}
    for x,y in zip(expected,run(truncated,pp)):np.testing.assert_array_equal(x,y)
    future=raw.copy()
    future.loc[future.date>=cut,['rv','O','I']]=[10.,3.,7.]
    for x,y in zip(expected,run(future,obs)):np.testing.assert_array_equal(x,y)
