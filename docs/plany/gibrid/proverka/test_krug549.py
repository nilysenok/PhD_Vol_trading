"""Synthetic K552 calendars, split, zeros, scaling and tie checks."""
import numpy as np
import pandas as pd
import krug549 as a


def raw_sample():
    ds=pd.date_range('2014-01-01',periods=60)
    return pd.concat([pd.DataFrame(dict(ticker=name,date=ds,rv=(1+j/17)*(1+np.arange(60)/20))) for j,name in enumerate(a.TICKERS)],ignore_index=True)


def train_sample():
    ds=pd.date_range('2015-03-01',periods=310);n=len(ds);u=np.sin(np.arange(n))*.2
    return pd.DataFrame(dict(ticker=a.TICKERS[0],date=ds,tp=ds+pd.Timedelta(days=1),h=1,B=1.,rv=1+np.arange(n)/100,X0=2.,X1=1.5,X2=1.,u549=u,v549=u/2,H549=np.sign(u)**2,z549=u/4,a549=u/5))


def test_edge_identity_and_incoming_inequality():
    rng=np.random.default_rng(99)
    x=rng.uniform(.01,10,size=(100,23));d=x[:,-1];o=x[:,0];m=x[:,1:-1].mean(axis=1)
    old=x[:,:22].mean(axis=1);new=x[:,1:].mean(axis=1)
    np.testing.assert_allclose(22*(new-old),d-o,atol=1e-13,rtol=1e-12)
    np.testing.assert_array_equal(abs(d-m)>abs(o-m),(d-o)*(d+o-2*m)>0)


def test_profile_scale_and_neutral_tolerance():
    raw=raw_sample();p=a.profile_series(raw)
    scaled=raw.copy();scaled.rv*=1e8;s=a.profile_series(scaled)
    for name in a.TICKERS:
        np.testing.assert_allclose(s[name][22:,:3],p[name][22:,:3]*1e8,rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(s[name][22:,3:],p[name][22:,3:],rtol=1e-12,atol=1e-14)
    np.testing.assert_array_equal(a.clean_small(np.array([1e-12,-1e-12,1.1e-12])),[0.,0.,1.1e-12])


def test_asof_prefix_mutation_and_missing_peer():
    raw=raw_sample();cut=pd.Timestamp('2014-02-15');query=pd.DataFrame(dict(ticker=a.TICKERS,date=cut))
    before=a.profile_queries(raw,query,a.profile_series(raw))
    prefix=raw[raw.date.lt(cut)].copy();pd.testing.assert_frame_equal(before,a.profile_queries(prefix,query,a.profile_series(prefix)))
    changed=raw.copy();changed.loc[changed.date.ge(cut),'rv']=999.
    pd.testing.assert_frame_equal(before,a.profile_queries(changed,query,a.profile_series(changed)))
    changed=raw.copy();changed.loc[changed.ticker.eq(a.TICKERS[0])&changed.date.eq('2014-02-01'),'rv']=0.
    assert not np.isfinite(a.profile_queries(changed,query,a.profile_series(changed)).a549.iloc[1])


def test_own_excluded_and_peer_individual_calendar():
    raw=raw_sample();cut=pd.Timestamp('2014-02-15');own=a.TICKERS[0]
    query=pd.DataFrame(dict(ticker=[own],date=[cut]));p=a.profile_series(raw);before=a.profile_queries(raw,query,p)
    changed=raw.copy();changed.loc[changed.ticker.eq(own),'rv']*=np.linspace(1,2,60)
    after=a.profile_queries(changed,query,a.profile_series(changed));np.testing.assert_array_equal(before.a549,after.a549)
    peer=a.TICKERS[1];raw=raw[~(raw.ticker.eq(peer)&raw.date.eq(cut-pd.Timedelta(days=1)))].copy();p=a.profile_series(raw)
    expected=[]
    for name in a.TICKERS[1:]:
        ds=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']);i=ds.searchsorted(cut,side='left')-1;assert ds[i]<cut;expected.append(p[name][i,6])
    np.testing.assert_array_equal(a.profile_queries(raw,query,p).a549,[np.mean(expected)])


def test_relative_loss_zero_and_exact_reference():
    F=np.array([[1.,2.,3.],[1.,2.,3.]])
    R=a.relative(np.array([0.,2.]),F)
    assert np.isfinite(R).all();np.testing.assert_array_equal(R[:,0],0.)
    np.testing.assert_allclose(R[0],np.log(F[0]),atol=1e-15,rtol=1e-14)


def test_first_within_tolerance():
    assert a.first_min(np.array([0.,-.5e-12,1.]))==0
    assert a.first_min(np.array([0.,-.5e-12,-1e-10]))==2
    assert a.first_min(np.zeros(3))==0


def test_A_calibration_independent_of_S_and_future(monkeypatch):
    monkeypatch.setattr(a.earlier,'legacy_fit',lambda p,c:None)
    p=train_sample();cut=pd.Timestamp('2016-01-01');tau=cut-pd.Timedelta(days=126)
    one=a.fit(p,cut);changed=p.copy();changed.loc[changed.date.ge(tau),'rv']*=10
    two=a.fit(changed,cut);np.testing.assert_array_equal(one[3],two[3])
    changed=p.copy();changed.loc[changed.tp.ge(cut),'rv']=1e10
    three=a.fit(changed,cut);np.testing.assert_array_equal(one[3],three[3])
    for x,y in zip(one[4][(1,a.TICKERS[0])][1],three[4][(1,a.TICKERS[0])][1]):
        for xx,yy in zip(x,y):np.testing.assert_array_equal(xx,yy)
    aa=p.tp.lt(tau)&p.tp.lt(cut);ss=p.date.ge(tau)&p.tp.lt(cut)
    assert not (aa&ss).any() and one[1][0,0]==aa.sum() and one[2][0,0]==ss.sum()


def test_constant_regression_cold_and_neutral(monkeypatch):
    R=np.array([[0.,1.,2.]]*30);model=a.regression(np.ones((30,2)),R)
    np.testing.assert_allclose(a.evaluate(np.ones((2,2)),model),[[0.,1.,2.],[0.,1.,2.]],atol=1e-14,rtol=1e-12)
    monkeypatch.setattr(a.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(a.earlier,'controls',lambda q,m:(np.ones(len(q)),np.ones(len(q))*2))
    p=train_sample();model=a.fit(p.iloc[:10],pd.Timestamp('2016-01-01'))
    V,D,constant,continuous,ok,choice,ref=a.decide(p.iloc[:3],model)
    np.testing.assert_array_equal(V,np.full((3,3),2.));assert not ok.any()
    model=a.fit(p,pd.Timestamp('2016-01-01'));q=p.iloc[:3].copy();q.H549=0.
    V,D,constant,continuous,ok,choice,ref=a.decide(q,model)
    np.testing.assert_array_equal(choice[:,0],ref);np.testing.assert_array_equal(V[:,0],continuous)


def test_zero_targets_stay_in_A_and_gap_is_excluded(monkeypatch):
    monkeypatch.setattr(a.earlier,'legacy_fit',lambda p,c:None)
    p=train_sample();cut=pd.Timestamp('2016-01-01');tau=cut-pd.Timedelta(days=126)
    p['h']=22;p['tp']=p.date+pd.Timedelta(days=22)
    A=p.tp.lt(tau);S=p.date.ge(tau)&p.tp.lt(cut)
    gap=p.date.lt(tau)&p.tp.ge(tau)&p.tp.lt(cut);assert gap.any()
    p.loc[A,'rv']=0.
    fitted=a.fit(p,cut)
    assert fitted[1][2,0]==A.sum() and fitted[2][2,0]==S.sum()
    np.testing.assert_array_equal(fitted[3][2,0],np.full(3,22/(22+A.sum())))
    changed=p.copy();changed.loc[gap,'rv']=1e9
    other=a.fit(changed,cut)
    np.testing.assert_array_equal(fitted[3],other[3])
    for x,y in zip(fitted[4][(22,a.TICKERS[0])][1],other[4][(22,a.TICKERS[0])][1]):
        for xx,yy in zip(x,y):np.testing.assert_array_equal(xx,yy)


def test_relative_loss_common_scale_invariant():
    F=np.array([[.2,.3,.1],[.5,.1,.9]]);y=np.array([.3,1.])
    np.testing.assert_allclose(a.relative(y,F),a.relative(1e8*y,1e8*F),atol=1e-14,rtol=1e-12)
