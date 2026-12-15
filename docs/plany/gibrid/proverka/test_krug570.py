import pytest
import pandas as pd
import numpy as np
import krug570 as m

def sample():
    y=np.zeros((36,9),float)
    y[:,:5]=np.arange(36)[:,None]+1
    y[:,5:]=36-np.arange(36)[:,None]
    y[-1,8]=0.
    j=np.zeros_like(y)
    j[26:,:5]=.5*y[26:,:5]
    d=pd.date_range('2014-12-01',periods=len(y),freq='D')
    return pd.DataFrame(dict(ticker=np.tile(list('abcdefghi'),36),date=np.repeat(d,9),rv=y.ravel(),jump=j.ravel()))

def test_boundary():
    s=sample()
    u=m.network(s)['a']
    assert u[:27].isna().all().all()
    v=u.iloc[27]
    np.testing.assert_array_equal(v[m.common[0]],.5)
    np.testing.assert_array_equal(v[list(m.common[1:])],[2.,0.,.5,.2])
    np.testing.assert_allclose(v[['x5','x22','x63','t5','t22','t63']],[1,1,.1,0,0,0],atol=1.e-15)
    np.testing.assert_allclose(v[['rise40','persist32','mean40','second40','gap20']],[.5,.5,.1,.05,.2])
    assert np.isfinite(u.iloc[-1]).all()
    pd.testing.assert_frame_equal(u,m.network(s.sample(frac=1,random_state=400))['a'])

def test_missing():
    s=sample()
    assert m.network(s.drop(index=2))['a'].iloc[27].isna().all()
    t=s.copy();t.loc[3,'jump']=np.nan
    assert m.network(t)['a'].iloc[27].isna().all()
    t=s.copy();t.loc[4,'date']=m.BAD;t.loc[t.ticker=='e','ticker']='IRAO'
    assert m.network(t)['a'].iloc[27].isna().all()
    t=s.copy();t.loc[t.ticker=='e','ticker']='IRAO';t.date+=m.BAD-t.date.min()
    assert m.network(t)['a'].iloc[27].isna().all()
    assert m.network(t)['IRAO'].iloc[27].isna().all()
    with pytest.raises(AssertionError):m.network(pd.concat([s,s.iloc[:1]]))

def test_extra():
    s=sample()
    t=s.iloc[[1]].assign(date=s.date.min()+pd.Timedelta(hours=2),rv=314.)
    pd.testing.assert_frame_equal(m.network(s)['a'],m.network(pd.concat([s,t]))['a'])

def test_tie():
    s=sample()
    s.loc[s.ticker=='f','rv']=s.loc[s.ticker=='a','rv'].to_numpy()
    assert m.network(s)['a'].iloc[27].isna().all()

def test_ranking():
    s=sample()
    rng=np.random.default_rng(42)
    y=rng.integers(0,7,(80,17,28)).astype(float);j=np.zeros_like(y)
    rows,idx,_,gap=m.select(y,j,3)
    y[:,:,23:]=rng.normal(1000,1,(80,17,5))
    for a,b in zip((rows,idx,gap),[m.select(y,j,3)[l] for l in (0,1,3)]):np.testing.assert_equal(a,b)
    for r,p,g in zip(rows,idx,gap):
        signs=np.sign(np.diff(y[r,:,:23]))
        def key(i):
            a=signs[i,:11]@signs[3,:11];b=signs[i,11:]@signs[3,11:]
            return -min(a,b),-a-b,i
        ranked=sorted([i for i in range(17) if i!=3],key=key)
        assert ranked[:4]+ranked[-4:]==list(p)
        assert g==(sum(key(i)[0] for i in p[4:])-sum(key(i)[0] for i in p[:4]))/44

def test_mutation(monkeypatch):
    s=sample()
    q=pd.DataFrame(dict(date=[s.date.unique()[28]],ticker=['a']))
    altered=s.copy();bad=(altered.date>=q.date.iloc[0])|((altered.ticker=='a')&(altered.date>=s.date.unique()[23]))
    altered.loc[bad,['rv','jump']]=0
    inputs=[]
    for panel in [s,altered,s[s.date<q.date.iloc[0]]]:
        obj=object();monkeypatch.setitem(m.STATES,id(obj),m.network(panel))
        inputs.append(m.enrich(obj,q))
    assert inputs[0].x22.item()==1.
    for t in inputs[1:]:pd.testing.assert_frame_equal(inputs[0],t)

def test_constant():
    s=sample()
    s.rv+=1
    s.jump=s.rv*.25
    v=m.network(s)['a'].iloc[27:]
    np.testing.assert_array_equal(v[['x5','x63','t5','t63','gap20']],0.)
    np.testing.assert_array_equal(v.mean40,.25)

def test_duplicate():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(56,4));r=np.abs(rng.normal(size=56));r[0]=0;r[-1]=10000
    Z=np.column_stack([X*2,X[:,0]])
    b,e,V=m.functional(X,r);beta,f,U=m.functional(Z,r)
    np.testing.assert_allclose(X@b,Z@beta,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(beta,np.linalg.pinv(Z)@(Z@beta),atol=1.e-13)
    assert m.supported(U,Z).all()
    Z[:,-1]+=1.e-6
    assert not m.supported(U,Z).any()
    assert abs(X@b).max()>1

def test_rank_zero():
    W=np.zeros((32,3));r=np.ones(32)
    b,e,V=m.functional(W,r)
    assert not len(V) and e==0 and np.all(b==0.)
    assert m.supported(V,W).all()
    assert not m.supported(V,W+.1).any()
    assert not m.nuisance(W,W[:,0])[2]

def test_projection():
    W=np.array([[1.,-2.,1.],[2.,-3.,2.],[3.,-4.,3.]])
    assert not m.nuisance(W,W[:,0])[2]
    a,q,on,V=m.nuisance(W,np.array([1.,2.,-4.]))
    assert on and abs(a[0]-a[-1])<1e-13
    np.testing.assert_allclose(W.T@q,0.,atol=1.e-13)
    assert m.diagnostic(dict(live=False,beta=a))==0

def test_one():
    q=np.tile([1.,-1.],50);r=np.ones(100);r[0]=15
    a,t,e=m.joint([(q,r)],True);b,u,e=m.joint([(q,r)],False)
    assert t==a[0]/2 and u==0 and 0<b[0]<a[0]<1
    assert abs(m.slope(q,r,a[0],t)[0])<1.e-11
    assert m.joint([],True)[1]==0

def test_two():
    q=np.tile([1.,-1.],50);r=np.where(q>0,100.,0.)
    for shared in (False,True):
        d,t,e=m.joint([(q,r),(-q,r)],shared)
        np.testing.assert_equal(d,[1.,-1.])
        assert t==0. and max(e)==0
    d,t,e=m.joint([(q,r),(q,r)],True)
    assert t==2/3 and d[0]==d[1]==1.

def test_interior():
    rng=np.random.default_rng(510)
    for _ in range(20):
        data=[(rng.normal(size=53),rng.lognormal(size=53)) for i in range(17)]
        d,t,e=m.joint(data,True)
        assert abs(sum(d)-18*t)<1.e-13
        for a,(q,r) in zip(d,data):
            assert abs(sum(q*(1-r*np.exp(-a*q)))+22*(a-t))<1.e-10
def test_regression(monkeypatch):
    rng=np.random.default_rng(57)
    v=pd.DataFrame(rng.normal(size=(50,len(m.COLS))),columns=m.COLS)
    v['date']=pd.date_range('2014-11-01',periods=len(v))
    v['tp']=v.date+pd.Timedelta(days=1)
    v['h']=1;v['ticker']='a';v['rv']=rng.uniform(1,3,len(v));v['B']=1.;v['target_jump']=.1
    v['x5']=2.
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    model=m.fit(v,v.tp.iloc[-2])
    z=m.fit(v.iloc[:-2],v.tp.iloc[-2])
    j=model[1][1,'a']
    assert j['n']==48
    for k in m.K:
        for name in 'PVT':
            np.testing.assert_array_equal(j['co'][k,name]['beta'],z[1][1,'a']['co'][k,name]['beta'])
    a=m.predict(v,model);b=m.predict(v.assign(x5=3,rv=9),model)
    np.testing.assert_array_equal(a[0],b[0])
    np.testing.assert_array_equal(a[4][:,1],a[2])
    np.testing.assert_allclose(a[0][:,0],a[4][:,0],atol=1.e-13)
    assert not j['co'][5,'P']['live']
    assert np.abs(np.log(a[0]/a[2][:,None])).max()<=1+1e-14
