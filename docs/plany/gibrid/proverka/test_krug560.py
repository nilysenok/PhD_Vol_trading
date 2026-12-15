import math
import numpy as np
import pandas as pd
import pytest
import krug560 as m


def test_blocks():
    e=np.zeros((4,5));f=e.copy()
    for j in range(4):e[j,:j+1]=1;f[j,:j+1]=(j+1)/10
    b=m.blocks(e.ravel()[None,:],f.ravel()[None,:])
    assert b['x5'][0]==pytest.approx(np.cov(np.arange(1,5)/5,np.arange(1,5)/10,ddof=0)[0,1])
    other=m.blocks(e[::-1].ravel()[None,:],f[::-1].ravel()[None,:])
    for k in b:np.testing.assert_allclose(b[k],other[k],atol=1e-16,rtol=0)
    assert m.blocks(np.zeros((1,20)),np.zeros((1,20)))['blocks'][0]==0
    assert m.blocks(np.r_[1.,np.zeros(19)][None,:],np.ones((1,20)))['x5'][0]==0


def test_bar_parts():
    stamps=pd.to_datetime(['2014-06-09','2014-06-10','2014-06-11','2014-06-11','2014-06-11'])+pd.to_timedelta([0,0,0,10,20],unit='min')
    r=np.array([0.,.2,-.4,.15,-.1])
    b=m.bar_features(pd.DataFrame(dict(timestamp=stamps,close=np.exp(r.cumsum()))))
    assert b.iloc[1]['first']==b.iloc[1].concentration==b.iloc[1].x22==1
    z=r[2:];energy=np.maximum(0,z*z-math.pi/4*abs(z)*(np.r_[0,abs(z[:-1])]+np.r_[abs(z[1:]),0]))
    assert b.iloc[2].x22==pytest.approx(np.dot(energy,energy)/energy.sum()**2)
    assert b.iloc[2].concentration==pytest.approx(np.sum(z**4)/np.sum(z*z)**2)
    assert b.iloc[0].y==b.iloc[0]['first']==b.iloc[0].x22==0


def test_regression_prior():
    x=np.arange(80,dtype=float).reshape(20,4);x[:,0]=2
    y=np.cos(x[:,1]);param,b,err=m.regression(x,y,.23)
    Z=m.prev.design(x,param)[0]
    rhs=Z.T@y;rhs[-1]+=22*.23
    np.testing.assert_allclose((Z.T@Z+22*np.eye(4))@b,rhs,atol=2e-13,rtol=0)
    assert b[0]==0 and err<1e-10
    x[:,-1]=8
    _,b,_=m.regression(x,y,100)
    assert b[-1]==0


def test_leave_self_out():
    a={'active':True,'live_last':True,'H':2.,'G':3.}
    b={'active':True,'live_last':True,'H':5.,'G':7.}
    jobs={(22,'A'):a,(22,'B'):b,(5,'C'):dict(b,G=900)}
    assert m.donor_prior(jobs,(22,'A'))==7/27
    a.update(H=1000,G=-500)
    assert m.donor_prior(jobs,(22,'A'))==7/27
    a['live_last']=False
    assert m.donor_prior(jobs,(22,'A'))==0


def training():
    q=pd.DataFrame(dict(ticker='AFLT',date=pd.bdate_range(m.START,periods=90),h=1,B=1.))
    q['tp']=q.date+pd.Timedelta(days=1)
    q['target_jump']=np.where(np.arange(len(q))%3,.4,0.)
    q['rv']=q.target_jump+.7
    for j,col in enumerate(m.COLS):q[col]=np.sin(np.arange(len(q))*.11+j)
    return q


def patch_controls(monkeypatch):
    monkeypatch.setattr(m.prev.earlier,'legacy_fit',lambda p,cut:None)
    monkeypatch.setattr(m.prev.earlier,'controls',lambda q,model:(None,np.ones(len(q))))


def test_maturity_and_query(monkeypatch):
    patch_controls(monkeypatch);p=training();cut=p.tp.iloc[70]
    model=m.fit(p,cut);q=p.iloc[-4:].copy();first=m.predict(q,model)
    changed=p.copy();changed.loc[changed.tp>=cut,['rv','target_jump']]=1e6
    second=m.predict(q,m.fit(changed,cut))
    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
    q[['rv','target_jump']]=99;q.tp=pd.Timestamp('2100-01-01')
    for a,b in zip(first,m.predict(q,model)):np.testing.assert_array_equal(a,b)
    assert m.fit(p,cut)[2][1,'AFLT']==70


def test_inactive(monkeypatch):
    patch_controls(monkeypatch);p=training()
    cold=m.fit(p,p.tp.iloc[10]);assert (m.predict(p.iloc[-2:],cold)[0]==1).all()
    p.target_jump=0
    job=m.fit(p,p.tp.iloc[70]);out=m.predict(p.iloc[-2:],job)
    assert not out[5].any() and np.all(out[0]==out[2][:,None])
    p.target_jump=.3
    assert not m.predict(p.iloc[-2:],m.fit(p,p.tp.iloc[70]))[5].any()


def test_stoploss_identity():
    for d in [np.array([.1,.5]),np.array([2.,3.]),np.array([.3,1.,2.,4.])]:
        A=d.mean();M=np.minimum(d,1).mean();tail=d>1;r=tail.mean()
        L=(d[tail]-1).mean() if tail.any() else 0.
        assert M+r*L==pytest.approx(A)
        if tail.all():assert M==r==1


def test_data_gate():
    with pytest.raises(AssertionError):m.read_raw('2018-12-31')


def test_profile_future_and_break():
    dates=pd.date_range(m.BAD-pd.Timedelta(days=30),periods=80)
    source=pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=1.,jump=np.arange(80)%2*.2)) for t in m.TICKERS],ignore_index=True)
    daily={t:pd.DataFrame(dict(first=.1,concentration=.2,x22=.3),index=dates) for t in m.TICKERS}
    cut=m.BAD+pd.Timedelta(days=1)
    query=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1,B=1.))
    def run(v):
        token=object();m.STATES[id(token)]=m.profile(v,daily)
        return m.append(token,query)[list(m.COLS)]
    first=run(source)
    changed=source.copy();changed.loc[changed.date>=cut,['rv','jump']]=500.
    pd.testing.assert_frame_equal(first,run(changed),check_exact=True)
    pd.testing.assert_frame_equal(first,run(source[source.date<cut]),check_exact=True)
    assert first.iloc[m.TICKERS.index('IRAO')].isna().any()
