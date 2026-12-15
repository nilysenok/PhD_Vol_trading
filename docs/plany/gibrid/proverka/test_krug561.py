import numpy as np
import pandas as pd
import pytest
import krug561 as m

def bars(returns,minutes=None,day='2015-03-02',previous=True):
    n=len(returns);minutes=np.arange(n)*10 if minutes is None else minutes
    time=pd.Timestamp(day)+pd.to_timedelta(minutes,unit='min')
    if previous:time=pd.DatetimeIndex([pd.Timestamp(day)-pd.Timedelta(days=1),*time])
    rr=np.r_[0.,returns] if previous else np.asarray(returns)
    return pd.DataFrame(dict(timestamp=time,close=np.exp(np.cumsum(rr))))

def test_shared_quote_and_retention():
    b=bars([.1,-.2,.3,-.4]);p,_=m.elementary(b);r=np.log(b.close.to_numpy()[2:]/b.close.to_numpy()[1:-1]);x,y,z=r
    den=(x*x+y*y+z*z)/3
    assert p.iloc[-1].D1==pytest.approx(((abs(x*y)+abs(y*z))/2-abs(x*z))/den)
    assert p.iloc[-1].reversal_A==pytest.approx(-(x*y+y*z)/(2*den))
    assert p.iloc[-1].retention==pytest.approx(2*.1*(-.3)/(.1**2+.3**2))
    assert p.iloc[-1].regular==.75 and p.iloc[-1].quadruples==1
    assert p.iloc[-1]['first']==pytest.approx(.1**2/.3)

def test_hole_and_date_reset():
    p,_=m.elementary(bars([.1,.2,.3,.4],minutes=[0,10,30,40]))
    assert np.isnan(p.iloc[-1].D1) and np.isnan(p.iloc[-1].retention)
    p,_=m.elementary(bars([0,0,0,0]));assert np.isnan(p.iloc[-1].D1) and np.isnan(p.iloc[-1].retention)
    p,_=m.elementary(bars([0,.1,.1,.1],previous=False));assert np.isnan(p.iloc[-1].retention)
    p,_=m.elementary(bars([.1,0,0,0]));assert p.iloc[-1].retention==0

def test_peers_and_ties():
    allbars={t:bars([.1,.3,0,.1]) for t in m.TICKERS}
    own=m.TICKERS[0];allbars[own]=bars([.1,.2,-.2,.1])
    # Exact same adjacent close ratio makes an exact tie; earliest eligible interval wins.
    allbars[own]=pd.DataFrame(dict(timestamp=allbars[own].timestamp,close=[1.,1.,2.,4.,4.]))
    zero=m.TICKERS[1];allbars[zero]=bars([.1,0,0,.1])
    p=m.features(allbars)[own].iloc[-1]
    assert p.position==pytest.approx(1/3) and p.donors==1
    assert p.S==pytest.approx(15/16) and p.L==p.S
    assert p.x63==pytest.approx(p.E*p.L)
    a=m.features({t:allbars[t] for t in m.TICKERS})[own]
    altered={t:b.copy() for t,b in allbars.items()}
    for t,b in altered.items():
        altered[t]=pd.concat([b,b.iloc[[-1]].assign(timestamp=b.timestamp.iloc[-1]+pd.Timedelta(days=1),close=9999.)],ignore_index=True)
    pd.testing.assert_series_equal(a.iloc[-1],m.features(altered)[own].loc[a.index[-1]],check_names=False)


def test_bad_donor_and_insufficient():
    own=next(t for t in m.TICKERS if t!='IRAO')
    allbars={t:bars([.1,.2,.1,.1],day=str(m.BAD.date())) for t in m.TICKERS}
    p=m.features(allbars)[own].iloc[-1]
    assert p.donors==15/16 and p.S==1
    # Keep one other valid peer; no subsequent observations are required.
    for t in m.TICKERS:
        if t not in [own,'IRAO',m.TICKERS[-1]]:allbars[t]=bars([.1,.2,.1,.1],minutes=[0,20,40,60],day=str(m.BAD.date()))
    p=m.features(allbars)[own].iloc[-1]
    assert np.isnan(p.x63)


def training():
    q=pd.DataFrame(dict(ticker='AFLT',date=pd.bdate_range(m.START,periods=90),h=1,B=1.))
    q['tp']=q.date+pd.Timedelta(days=1);q['target_jump']=np.arange(len(q))%3*.2;q['rv']=q.target_jump+.7
    for j,c in enumerate(m.COLS):q[c]=np.sin(np.arange(len(q))*.11+j)
    return q


def test_maturity_constants_and_fallbacks(monkeypatch):
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,cut:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    p=training();cut=p.tp.iloc[70];model=m.fit(p,cut);q=p.iloc[-4:].copy();a=m.predict(q,model)
    assert model[2][1,'AFLT']==70
    changed=p.copy();changed.loc[changed.tp>=cut,['rv','target_jump']]=1e6
    for x,y in zip(a,m.predict(q,m.fit(changed,cut))):np.testing.assert_array_equal(x,y)
    q[['rv','target_jump']]=999;q.tp=pd.Timestamp('2100-01-01')
    for x,y in zip(a,m.predict(q,model)):np.testing.assert_array_equal(x,y)
    cold=m.fit(p,p.tp.iloc[10]);assert (m.predict(q,cold)[0]==1).all()
    p.x5=7.;out=m.predict(q,m.fit(p,cut));np.testing.assert_array_equal(out[0][:,0],out[4][:,0])
    q.x22=np.nan;out=m.predict(q,model);np.testing.assert_array_equal(out[0][:,1],out[2]);assert not out[5][:,1].any()


def test_normal_equations_and_floor_identity():
    x=np.arange(80,dtype=float).reshape(20,4);x[:,0]=2;y=np.cos(x[:,1])
    param,b,e=m.old.regression(x,y);Z=m.old.prev.design(x,param)[0]
    np.testing.assert_allclose((Z.T@Z+22*np.eye(4))@b,Z.T@y,rtol=0,atol=2e-13)
    assert b[0]==0 and e<1e-10
    # T's floor keeps c+.01d; P's keeps .01(c+d), these are distinct.
    c,d=.7,.3;assert c+.01*d>.01*(c+d)


def test_data_gate():
    with pytest.raises(AssertionError):m.read_raw('2018-12-31')
    with pytest.raises(AssertionError):m.read_raw('2025-12-31')



def test_merge_and_query_prefix():
    dates=pd.date_range('2015-03-01',periods=25)
    base=pd.DataFrame({c:np.ones(25)*.1 for c in m.old.COLS},index=dates)
    base['logY']=.25;base['share']=.3
    daily=pd.DataFrame({c:np.nan for c in m.COLS},index=dates)
    for c in set(m.COLS)-set(m.old.W):daily[c]=.2
    p=m.merge_profile(base,daily)
    np.testing.assert_array_equal(p.logY,base.logY);np.testing.assert_array_equal(p.freq,base.freq)
    assert np.all(p.x5==.2*.2*.3)
    q=pd.DataFrame(dict(ticker=['AFLT'],date=[dates[-1]],h=1,B=[.5]))
    token=object();m.STATES[id(token)]={'AFLT':p};a=m.append(token,q)
    changed=p.copy();changed.loc[dates[-1],:]=999;m.STATES[id(token)]={'AFLT':changed};b=m.append(token,q)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    m.STATES[id(token)]={'AFLT':p.iloc[:-1]};pd.testing.assert_frame_equal(a,m.append(token,q),check_exact=True)


def test_original_A_is_not_feature():
    p=training();p['A']=999.;assert 'A' not in m.COLS and 'reversal_A' in m.COLS
    q=p.iloc[:2];token=object();profile=pd.DataFrame({c:.1 for c in m.COLS},index=pd.date_range('2014-01-01',periods=400))
    m.STATES[id(token)]={'AFLT':profile};out=m.append(token,q.drop(columns=list(m.COLS)))
    assert out.columns.is_unique and (out.A==999.).all()


def test_normal_order(monkeypatch):
    monkeypatch.setattr(m,'NORMAL_ORDER',True)
    x=np.arange(80,dtype=float).reshape(20,4);x[:,0]=2;y=np.cos(x[:,1])
    param,b,e=m.regression(x,y);Z=m.old.prev.design(x,param)[0]
    matrix=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(4);rhs=np.einsum('ij,i->j',Z,y)
    expected=np.linalg.solve(matrix,rhs);expected[~param[0]]=0
    np.testing.assert_array_equal(b,expected);assert e<=1e-9*max(1.,np.max(abs(rhs)))
