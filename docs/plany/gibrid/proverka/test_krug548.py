"""Synthetic K551 checks, no real data or executor imports."""
import numpy as np
import pandas as pd
import krug548 as a


def sample():
    dates=pd.date_range('2014-01-01',periods=40)
    rows=[]
    for i,name in enumerate(a.TICKERS):
        y=np.linspace(1.,3.,40)*(1+i/17)
        q=.2+.1*np.sin(np.arange(40)*.3+i)
        rows.append(pd.DataFrame(dict(ticker=name,date=dates,rv=y,O=q*y)))
    return pd.concat(rows,ignore_index=True)


def test_covariance_identity():
    y=np.array([1.,2.,3.,4.,5.]);q=np.array([.1,.2,.3,.2,.8])
    covariance=np.mean((y-y.mean())*(q-q.mean()))
    np.testing.assert_allclose(np.sum(y*q)/np.sum(y)-q.mean(),covariance/y.mean(),rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(np.sum(1e8*y*q)/np.sum(1e8*y)-q.mean(),covariance/y.mean(),rtol=1e-14,atol=1e-14)
    assert np.sum(y*q)!=np.sum(y*q[::-1])


def test_constant_size_has_no_covariance_signal():
    raw=sample();raw['O']=raw.O/raw.rv;raw['rv']=1.
    p=a.phase_series(raw)
    for x in p.values():np.testing.assert_allclose(x[21:,0]-x[21:,1],0.,atol=1e-15,rtol=1e-14)


def test_prefix_and_future_mutation():
    raw=sample();cut=pd.Timestamp('2014-02-03')
    query=pd.DataFrame(dict(ticker=a.TICKERS,date=cut))
    full=a.phase_queries(raw,query,a.phase_series(raw))
    prefix=raw[raw.date.lt(cut)].copy()
    same=a.phase_queries(prefix,query,a.phase_series(prefix))
    pd.testing.assert_frame_equal(full,same)
    mutated=raw.copy();mutated.loc[mutated.date.ge(cut),'O']=100.
    pd.testing.assert_frame_equal(full,a.phase_queries(mutated,query,a.phase_series(mutated)))


def test_market_excludes_own():
    raw=sample();query=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=[pd.Timestamp('2014-02-03')]))
    before=a.phase_queries(raw,query,a.phase_series(raw))
    changed=raw.copy();changed.loc[changed.ticker.eq(a.TICKERS[0]),'O']*=2
    after=a.phase_queries(changed,query,a.phase_series(changed))
    np.testing.assert_array_equal(before.newM,after.newM)
    assert before.newa.iloc[0]!=after.newa.iloc[0]


def test_missing_peer_or_zero_size_invalidates_full_profile():
    raw=sample();raw.loc[raw.ticker.eq(a.TICKERS[0])&raw.date.eq('2014-01-25'),'rv']=0.
    q=pd.DataFrame(dict(ticker=[a.TICKERS[1]],date=[pd.Timestamp('2014-02-03')]))
    assert not np.isfinite(a.phase_queries(raw,q,a.phase_series(raw)).newM.iloc[0])
    q.date=pd.Timestamp('2014-01-02')
    assert not np.isfinite(a.phase_queries(raw,q,a.phase_series(raw)).newM.iloc[0])


def test_scalar_boundaries_zero_and_stationarity():
    assert a.scalar(np.zeros(30),np.ones(30)*100)==0
    assert a.scalar(np.ones(30),np.ones(30)*100)==1
    assert a.scalar(np.ones(30),np.zeros(30))==-1
    x=np.linspace(-1,1,100);r=np.exp(.3*x)
    g=a.scalar(x,r)
    assert abs(np.sum(x*(1-r*np.exp(-g*x)))+22*g)<1e-12


def test_joint_synchrony_changes_product():
    m=np.array([-1.,-1.,1.,1.]);e=np.array([-1.,-1.,1.,1.])
    assert np.mean(m*e)!=np.mean(m*np.roll(e,1))


def test_projection_constant_and_regularized_residual():
    W=np.arange(60.).reshape(30,2);s=np.ones(30)
    info=a.old.projection(W,s);x,ok=a.old.project(W,s,np.repeat(info[None,:],30,axis=0))
    np.testing.assert_array_equal(x,0.);assert ok.all()
    s=np.sin(np.arange(30.));info=a.old.projection(W,s)
    Z=W-W.mean(axis=0);b=np.linalg.solve(Z.T@Z+22*np.eye(2),Z.T@(s-s.mean()))
    np.testing.assert_allclose(info[4:6],b,rtol=1e-12,atol=1e-14)


def test_asynchronous_peer_uses_its_own_last_strict_date():
    raw=sample();cut=pd.Timestamp('2014-02-03');peer=a.TICKERS[0];own=a.TICKERS[1]
    raw=raw[~(raw.ticker.eq(peer)&raw.date.eq(cut-pd.Timedelta(days=1)))].copy()
    profiles=a.phase_series(raw);query=pd.DataFrame(dict(ticker=[own],date=[cut]))
    out=a.phase_queries(raw,query,profiles)
    last={}
    for name in a.TICKERS:
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']);pos=axis.searchsorted(cut,side='left')-1
        assert axis[pos]<cut;last[name]=profiles[name][pos]
    M=np.mean([v[0] for name,v in last.items() if name!=own]);N=np.mean([v[1] for name,v in last.items() if name!=own])
    np.testing.assert_array_equal(out.newM,[M]);np.testing.assert_array_equal(out.newa,[last[own][1]-N])


def test_known_broken_irai_day_invalidates_peer_profile():
    raw=sample();days=pd.date_range(pd.Timestamp(a.BAD)-pd.Timedelta(days=30),periods=40)
    raw['date']=np.tile(days,17)
    query=pd.DataFrame(dict(ticker=[n for n in a.TICKERS if n!='IRAO'][0],date=pd.Timestamp(a.BAD)+pd.Timedelta(days=1)),index=[0])
    assert not np.isfinite(a.phase_queries(raw,query,a.phase_series(raw)).newM.iloc[0])


def test_cold_fit_and_missing_query_return_D(monkeypatch):
    monkeypatch.setattr(a,'controls',lambda q,model:(np.ones(len(q)),np.ones(len(q))*2))
    q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],h=[1],newM=[.2],newa=[.1],newc=[.3]))
    model=(None,np.zeros((3,17),int),np.zeros((3,17,3,2)),np.zeros((3,17)),[np.zeros((3,17,2*p+4)) for p in (1,2,3)],np.zeros((3,17,3)))
    V,C,U,ready,shift=a.predict(q,model)
    np.testing.assert_array_equal(V,[[2.,2.,2.]]);np.testing.assert_array_equal(U,[2.]);np.testing.assert_array_equal(shift,0.);assert ready.all()
    q.loc[0,'newa']=np.nan
    V,C,U,ready,shift=a.predict(q,model)
    np.testing.assert_array_equal(V,[[2.,2.,2.]]);np.testing.assert_array_equal(U,[2.]);assert not ready.any()
