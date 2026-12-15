import numpy as np
import pandas as pd
import pytest
import krug562 as m

def stream(vals,minutes=None,day='2015-03-19'):
    if minutes is None:minutes=10*np.arange(len(vals)+1)
    dates=pd.Timestamp(day)+pd.to_timedelta(minutes,unit='min')
    return pd.DataFrame(dict(timestamp=dates,close=np.exp(np.r_[0,np.cumsum(vals)])))

def test_odd_split_and_order():
    v=stream([-.01,-.01,1,.01,.01]);d=stream([.01,.01,-3,.01,.01])
    f=m.features(dict(a=v,b=d,c=d))
    assert f['a'].iloc[0].x63==pytest.approx(2)
    assert f['a'].iloc[0].crossEL==pytest.approx(0)
    assert f['a'].iloc[0].bothL==pytest.approx(1)
    assert f['a'].iloc[0].donor562==2/16
    assert m.features(dict(a=v,b=d))['a'].empty

def test_time_gaps_and_overlap():
    p=stream([.1]*5,[0,10,20,40,50,60]);d=stream([0]*6)
    assert len(m.returns(p,'a'))==4
    q=m.features(dict(a=p,b=d,c=d))['a'].iloc[0]
    assert q.overlapE==q.overlapL==1 and q.x63==q.jE==q.jL==0
    d.timestamp+=pd.Timedelta(minutes=1)
    assert m.features(dict(a=p,b=d,c=d))['a'].empty
    with pytest.raises(AssertionError):m.returns(pd.concat([p,p]),'a')

def test_break_and_future_prefix():
    q=stream([.07]*5,day=m.BAD);p=stream([-.07]*5)
    assert m.returns(q,'IRAO').empty
    today=dict(a=q,b=q,IRAO=q)
    assert m.features(today)['a'].empty
    today['c']=q
    full={k:pd.concat([b,p]) for k,b in today.items()}
    mutated={k:pd.concat([b,p.assign(close=p.close**2)]) for k,b in today.items()}
    for panel in [full,mutated]:
        for t,f in m.features(panel).items():
            pd.testing.assert_frame_equal(f.loc[f.index<=m.BAD],m.features(today)[t],check_index_type=False)

def group():
    rng=np.random.default_rng(116)
    pack={}
    for j in range(4):
        n=22+j
        X=rng.normal(size=(n,4));X[:,0]=X[:,-1];X[:,1]=0
        y=rng.uniform(-1,1,n);w=rng.uniform(.5,2,n)
        pack[j]=dict(X=X,z=y,w=w,tp=np.arange(n),moment=m.moment(X,y,w),param=(np.ones(4,bool),))
    return pack

def brute(pack,k):
    blocks=[];ys=[];eye=np.eye(25);cols=9 if k==5 else 3
    for j in [1,2,3]:
        v=pack[j];X=v['X'];M=np.zeros((len(X),cols+1))
        s=(j-1)*3 if k==5 else 0
        M[:,s:s+3]=X[:,:3];M[:,cols]=X[:,3]
        if k==22:M=np.column_stack((M,eye[v['tp']]))
        blocks.append(M*np.sqrt(v['w'])[:,None]);ys.append(v['z']*np.sqrt(v['w']))
    penalty=np.sqrt(22)*np.eye(cols+1,blocks[0].shape[1])
    return np.linalg.lstsq(np.vstack([*blocks,penalty]),np.r_[np.concatenate(ys),np.zeros(cols+1)],rcond=None)[0][cols]

@pytest.mark.parametrize('k',[5,22])
def test_schur_identical_to_full(k):
    pack=group()
    b=m.centers(pack)[0][k,'P']
    assert b==pytest.approx(brute(pack,k),abs=1e-14)
    pack[0]['z'][:]=100;pack[0]['X'][:]=11
    assert m.centers(pack)[0][k,'P']==b

def test_unique_and_common_offsets():
    pack=group();b=m.centers(pack)[0][22,'P']
    for j,v in pack.items():v['z']+=np.sin(v['tp'])
    assert m.centers(pack)[0][22,'P']==pytest.approx(b,abs=1e-14)
    for j,v in pack.items():v['tp']+=100*j
    assert m.centers(pack)[0][22,'P']==0
    assert set(m.centers({0:pack[0]})[0].values())=={0.}

def test_newton_and_boundaries():
    X=np.array([[.2,0],[.4,1],[-.2,2]])
    r=np.array([0.,2.,1.]);w=(1+r)/2;z=(r-1)/(r+1)
    M,b=m.moment(X,z,w);beta,err=m.solve(M,b,-.2)
    np.testing.assert_allclose((2*X.T@(X*(1+r)[:,None])+88*np.eye(2))@beta,2*X.T@(r-1)+88*np.array([0,-.2]),atol=1e-13)
    assert err<1e-12
    assert (np.exp(2*np.arcsinh(np.array([-10,1,5])))>0).all()

def test_causal_query_and_training(monkeypatch):
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,cut:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    p=pd.DataFrame(dict(ticker='AFLT',date=pd.bdate_range(m.START,periods=90),h=1,B=1.))
    p['tp']=p.date+pd.Timedelta(days=1);p['target_jump']=np.arange(len(p))%3*.2;p['rv']=p.target_jump+.7
    for j,c in enumerate(m.COLS):p[c]=np.sin(np.arange(len(p))*.11+j)
    p.x5=3.;p.x22=3.;p.loc[1,['target_jump','rv']]=0
    cut=p.tp.iloc[70];model=m.fit(p,cut);q=p.iloc[-4:].copy();a=m.predict(q,model)
    assert model[2][1,'AFLT']==70
    np.testing.assert_array_equal(a[0][:,:2],a[4][:,:2])
    changed=p.copy();changed.loc[changed.tp>=cut,['rv','target_jump']]=1e6
    q[['rv','target_jump']]=999;q.tp=pd.Timestamp('2100-01-01')
    for trial in [changed,p.iloc[:70]]:
        for x,y in zip(a,m.predict(q,m.fit(trial,cut))):np.testing.assert_array_equal(x,y)
    cold=m.fit(p,p.tp.iloc[10]);assert (m.predict(q,cold)[0]==1).all()
    q.x63=np.nan;out=m.predict(q,model);np.testing.assert_array_equal(out[0][:,2],out[2]);assert not out[5][:,2].any()

def test_gates():
    with pytest.raises(AssertionError):m.read_raw('2018-12-31')
    with pytest.raises(AssertionError):m.read_raw('2025-12-31')
