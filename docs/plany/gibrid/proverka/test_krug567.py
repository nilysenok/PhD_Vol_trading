import numpy as np
import pandas as pd
import pytest
import krug567 as m

def make(events,level=None,frac=None):
    e=np.asarray(events,float);n=len(e)
    if level is None:level=np.arange(n)/(n+1)
    if frac is None:frac=np.arange(1,n+1)/(n+1)*e
    return pd.DataFrame(dict(event=e,m=level,fraction=frac,p=(np.arange(n)+1)/n),index=pd.date_range('2015-03-01',periods=n))

def test_gates():
    for edge in ['2016-12-31','2018-12-31','2019-12-31']:
        with pytest.raises(AssertionError):m.read_raw(edge)

def test_linear_cov():
    a=np.array([[.4,.4,.4],[0,.1,.4],[.2,.3,.1],[0.,.9,.4]])
    b=np.array([[0,1,1],[0,0,1],[.3,.3,.3],[.4,.9,0.]])
    mu,nu,va,vb,c,r=m.covariances(a,b)
    for i in range(len(a)):
        direct=np.cov(a[i],b[i],bias=True)
        reverse=np.cov(a[i,::-1],b[i],bias=True)
        np.testing.assert_allclose([va[i],vb[i],c[i],r[i]],[direct[0,0],direct[1,1],direct[0,1],reverse[1,0]],atol=1e-15)
    assert c[0]==r[0]==c[2]==r[2]==0 and c[1]>0>r[1]
    assert c[3]!=-r[3]

def test_spell():
    e=[1,1,1,1,0,1,1,1,1,0]
    x=m.history(make(e))
    assert x.x5.iloc[:5].isna().all()
    assert x.x5.iloc[5]==0 and x.x63.iloc[:8].isna().all()
    assert x.age63.iloc[8]==np.log(5) and np.isnan(x.x63.iloc[-1])
    assert x.x5.iloc[8]==pytest.approx(np.log(5)*3/11)
    assert x.t5.iloc[8]==pytest.approx(np.log(5)*13/22)
    src=make(e);src.iloc[6,src.columns.get_loc('m')]=np.nan
    assert m.history(src).x5.iloc[6:].isna().all()
    assert m.history(make([0,np.nan,1,1,1,1])).x5.isna().all()

def test_decay():
    d=make([0,1,1,1,1],[0,.2,.4,.9,.1],[0,.1,.4,.6,.3])
    z=m.history(d).iloc[-1]
    assert z.x63<0<z.t63
    assert z.x63==pytest.approx(np.cov([.2,.4,.9],[.3,.2,-.3],bias=True)[0,1])
    assert z.t63==pytest.approx(np.cov([.9,.4,.2],[.3,.2,-.3],bias=True)[0,1])
    assert z.diff63==pytest.approx(.2/3)
    const=m.history(d.assign(m=.3)).iloc[-1]
    assert const.x63==const.t63==0

def test_transitions():
    e=np.ones(23);e[[0,1,11,22]]=0
    d=make(e);r=m.history(d)
    assert r.x22.iloc[:-1].isna().all()
    z=r.iloc[-1];assert z.weight22==3/22 and z.post22==2/3
    assert z.x22==pytest.approx(np.cov([0,1/24,11/24],[0,1,1],bias=True)[0,1])
    assert z.t22==pytest.approx(np.cov([11/24,1/24,0],[0,1,1],bias=True)[0,1])
    assert z.coverage22==pytest.approx((1+2+12)/23/3)
    for j in [0,5,22]:
        broken=d.copy();broken.loc[d.index[j],'m']=np.nan
        assert m.history(broken).x22.isna().all()
    e[11]=1
    assert m.history(make(e)).x22.isna().all()

def test_peers():
    d=pd.date_range(end=m.BAD,periods=3)
    raw=pd.concat([pd.DataFrame(dict(date=d,rv=1.,jump=j,ticker=t)) for j,t in enumerate(['a','IRAO'])]+
                  [pd.DataFrame(dict(date=d,rv=0.,jump=0.,ticker='z'))])
    groups=m.peers(raw)
    assert groups['z'].fraction.eq(0).all() and groups['a'].m.iloc[0]==.5
    assert groups['IRAO'].m.iloc[0]==0 and np.isnan(groups['IRAO'].event.iloc[-1])
    assert groups['a'].p.iloc[-1]==1/16 and np.isnan(groups['a'].m.iloc[-1])
    pd.testing.assert_frame_equal(groups['z'],m.peers(raw.iloc[::-1])['z'])
    with pytest.raises(AssertionError):m.peers(pd.concat([raw,raw.iloc[:1]]))

def test_future(monkeypatch):
    x=make([0,1,0,0,1]*8)
    q=pd.DataFrame(dict(date=[x.index[27]],ticker=['i']))
    expected=None
    for n,v in enumerate([x,x.iloc[:27],x.where(x.index.to_series()<x.index[27],0.,axis=0)]):
        state=m.history(v)
        raw=object()
        monkeypatch.setitem(m.STATES,id(raw),{'i':state})
        current=m.enrich(raw,q)
        assert current.x22.iloc[0]==state.x22.iloc[26]
        if expected is not None:pd.testing.assert_frame_equal(current,expected)
        expected=current
def test_drop_and_tie():
    assert m.drop_quarter(np.array([22]),np.array([.3]),np.array([2]))==0
    assert m.drop_quarter(np.array([22,21]),np.array([-.3,.3]),np.ones(2))==0
    assert m.drop_quarter(np.array([22,22]),np.array([-.3,.3]),np.ones(2))==pytest.approx(.3/23)
    assert m.drop_quarter(np.array([22,22]),np.array([1.,-1.-1e-13]),np.ones(2))==pytest.approx((-1.-1e-13)/23)
    assert m.action(5,np.ones(100),np.zeros(100),np.arange(100)//25)==0

def test_minimax():
    n=np.ones(2)*22
    # Positive minimum at intersection: v1=22, v2=122; u1=9, u2=19.
    assert m.worst(n,np.array([4.5,9.5]),np.array([0.,50.]))==pytest.approx(.2)
    assert m.worst(n,np.array([-4.5,-9.5]),np.array([0.,50.]))==pytest.approx(-.2)
    assert m.worst(n,np.array([0.,9.5]),np.ones(2))==0
    assert m.worst(n,np.array([-4.5,9.5]),np.ones(2))==0
    assert m.worst(n,np.array([100.,250.]),np.ones(2))==pytest.approx(1)
    rng=np.random.default_rng(42)
    for count in (1,3,7):
        grid=np.linspace(-1,1,10001)
        g=rng.uniform(size=count);h=rng.uniform(size=count);n=rng.integers(1,30,count)
        ans=m.worst(n,g,h)
        fun=lambda d:np.max((n.sum()/n)*(h*d**2/2-g*d),axis=-1)+11*np.square(d).ravel()
        assert fun(np.array([ans]))[0]<=fun(grid[:,None]).min()+1e-14

def test_exact():
    r=np.array([0.,.5,.9,1,5,8,90]);q=np.linspace(-.8,.9,len(r))
    fun=lambda d:(r*np.expm1(-d*q)+d*q).sum()+11*d*d
    for d in np.arange(-.9,1,.1):
        assert m.gradient(d,r,q)==pytest.approx((fun(d+1e-6)-fun(d-1e-6))/2e-6,abs=1e-7)
        nz=r>0
        y=r[nz];w=np.exp(q[nz]*d);v=y/w
        np.testing.assert_allclose((v-np.log(v)-1)-(y-np.log(y)-1),y*np.expm1(-q[nz]*d)+q[nz]*d,atol=1e-13)
    ans=m.exact(r,q)
    assert fun(ans)<=min(map(fun,np.linspace(-1,1,2001)))+1e-14
    assert m.exact(np.ones(7),q)==0
    assert m.exact(np.full(2,1e3),np.ones(2))==1
    assert m.exact(np.full(2,1e3),-np.ones(2))==-1

def test_regression(monkeypatch):
    import krug566 as prev
    rng=np.random.default_rng(57)
    v=pd.DataFrame(rng.normal(size=(309,len(m.COLS))),columns=m.COLS)
    v['date']=pd.date_range('2014-11-01',periods=len(v))
    v['tp']=v.date+pd.Timedelta(days=1)
    v['h']=1;v['ticker']='a';v['rv']=rng.uniform(1,3,len(v));v['B']=1.;v['target_jump']=.1
    v.loc[1,['rv','target_jump']]=0
    v['x5']=2.
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    model=m.fit(v,v.tp.iloc[-2])
    z=m.fit(v.iloc[:-2],v.tp.iloc[-2])
    baseline=prev.fit(v,v.tp.iloc[-2])
    j=model[1][1,'a']
    assert j['n']==307
    for k in m.K:
        np.testing.assert_array_equal(j['co'][k,'V'][1],baseline[1][1,'a']['co'][k,'V'][1])
        for name in 'PVT':
            p,beta,err,_=j['co'][k,name]
            np.testing.assert_array_equal(beta,z[1][1,'a']['co'][k,name][1])
            r=j['data'][k]
            X=m.old.prev.design(v[list(m.WK[k])].to_numpy()[:-2],j['co'][k,'V'][0])[0]
            block=np.vstack([X*np.sqrt(r['w'])[:,None],np.sqrt(22)*np.eye(X.shape[1])])
            if name=='V':target=r['z']
            else:target=m.old.prev.design(v[[f'{"x" if name=="P" else "t"}{k}']].to_numpy()[:-2],p)[0][:,0]
            answer=np.r_[target*np.sqrt(r['w']),np.zeros(X.shape[1])]
            np.testing.assert_allclose(beta[:X.shape[1]],np.linalg.lstsq(block,answer,rcond=None)[0],atol=1e-14)
    assert j['co'][5,'P'][1][-1]==0
    x=m.predict(v,model)
    np.testing.assert_array_equal(x[4],prev.predict(v,baseline)[4])
    np.testing.assert_array_equal(x[0][:,0],x[4][:,0])
    np.testing.assert_array_equal(x[0],m.predict(v.assign(x5=3,rv=9),model)[0])
    assert (x[0]>0).all()
