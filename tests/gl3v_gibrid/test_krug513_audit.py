"""Independent K516/K516A synthetic chronology and hierarchy tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit513',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug513.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def raw():
 dates=pd.date_range('2014-06-02',periods=60,freq='B')
 return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=np.arange(1.,61.)+j)) for j,t in enumerate(a.TICKERS)],ignore_index=True)


def test_last22_strictly_prior_and_positive_no_zero_skipping():
 r=raw();date=np.sort(r.date.unique())[30];q=pd.DataFrame(dict(ticker=['AFLT'],date=[date]));z=a.features(r,q)
 np.testing.assert_array_equal(z.B,[np.mean(np.arange(9.,31.))]);assert z.A.iloc[0]==1
 future=r.copy();future.loc[future.date>=date,'rv']=1e10
 pd.testing.assert_frame_equal(z,a.features(future,q),check_exact=True)
 pd.testing.assert_frame_equal(z,a.features(r[r.date<date],q),check_exact=True)
 changed=r.copy();changed.loc[changed.ticker.eq('AFLT')&changed.date.eq(np.sort(r.date.unique())[10]),'rv']=0
 assert np.isnan(a.features(changed,q).B.iloc[0])


def test_width_excludes_own_and_requires_all16():
 r=raw();date=np.sort(r.date.unique())[30];q=pd.DataFrame(dict(ticker=['AFLT'],date=[date]));z=a.features(r,q)
 assert z.peer.iloc[0]==1
 own=r.copy();own.loc[own.ticker.eq('AFLT'),'rv']=1.
 assert a.features(own,q).peer.iloc[0]==z.peer.iloc[0]
 missing=r.loc[~r.ticker.eq('VTBR')]
 assert np.isnan(a.features(missing,q).peer.iloc[0])


def test_width_threshold_at_nine_and_ties_not_acceleration():
 r=raw();date=np.sort(r.date.unique())[30];q=pd.DataFrame(dict(ticker=['AFLT'],date=[date]))
 for ticker in a.TICKERS[10:]:r.loc[r.ticker.eq(ticker),'rv']=1.
 assert a.features(r,q).peer.iloc[0]==1
 r.loc[r.ticker.eq(a.TICKERS[9]),'rv']=1.
 assert a.features(r,q).peer.iloc[0]==0


def test_zero_target_preserves_calendar_shift_and_iraо_bad_window():
 r=raw();dates=np.sort(r.date.unique());r.loc[r.ticker.eq('AFLT')&r.date.eq(dates[30]),'rv']=0
 p=a.pairs(r);q=p[p.ticker.eq('AFLT')&p.h.eq(1)&p.date.eq(dates[29])].iloc[0]
 assert q.tp==dates[30] and q.rv==0 and q.R==0
 dates=pd.date_range('2014-12-01',periods=60,freq='B');r=pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=1.)) for t in a.TICKERS],ignore_index=True)
 q=pd.DataFrame(dict(ticker=['IRAO'],date=[pd.Timestamp('2015-01-21')]))
 assert np.isnan(a.features(r,q).B.iloc[0])


def train():
 return pd.DataFrame(dict(ticker=['AFLT','ALRS','ALRS'],tp=pd.to_datetime(['2014-12-01','2014-12-02','2014-12-02']),h=[1,1,5],R=[1.,3.,3.],B=1.,A=0.,peer=0.))


def test_global_equal_weight_realization_dates_not_51_rows():
 p=train();m=a.fit(p,'2015-01-01',5);g=(22+1+3)/24
 assert m['global_centers'][0]==g
 h=(22*g+1+3)/24
 assert m['h_centers'][0,1]==h
 own=(22*h+3)/23
 assert m['personal'][0,1,'ALRS']==own
 duplicated=pd.concat([p,p.iloc[[2]]],ignore_index=True)
 assert a.fit(duplicated,'2015-01-01',5)['global_centers'][0]==g


def test_zero_R_used_bad_corporate_action_and_equal_cutoff_excluded():
 p=pd.DataFrame(dict(ticker=['AFLT','IRAO','ALRS'],tp=pd.to_datetime(['2014-12-01','2015-01-20','2015-04-01']),h=1,R=[0.,100.,99.],B=1.,A=0.,peer=0.))
 m=a.fit(p,'2015-04-01',5)
 assert m['n']==1 and m['zeros']==1 and m['global_centers'][0]==22/23
 assert m['global_centers'][1]==1 and m['h_centers'][1,22]==1 and m['personal'][1,22,'AFLT']==1


def test_future_label_mutation_and_deletion_fixed_query():
 p=train();future=p.iloc[[0]].copy();future['tp']=pd.Timestamp('2015-01-01');future['R']=999.;history=pd.concat([p,future],ignore_index=True)
 model=a.fit(history,'2015-01-01',22);assert model==a.fit(p,'2015-01-01',22)
 query=pd.DataFrame(dict(ticker=['AFLT','ALRS'],h=[1,5],B=[2.,4.],A=0.,peer=0.))
 np.testing.assert_array_equal(a.predict(query,model,22),a.predict(query,a.fit(p,'2015-01-01',22),22))


def test_gates_no_real_data_before_tests_and_signal():
 assert not a.EARLY_APPROVED and not a.FINAL_APPROVED
 with pytest.raises(AssertionError,match='permission'):a.read_raw('2018-12-31')
 with pytest.raises(AssertionError,match='early'):a.early()
 with pytest.raises(AssertionError,match='final-period'):a.audit_final()


def test_method_specific_missing_width_preserves_other_signals():
 r=raw();dates=np.sort(r.date.unique());r.loc[r.ticker.eq('VTBR')&r.date.eq(dates[10]),'rv']=0
 query=pd.DataFrame(dict(ticker=['AFLT'],date=[dates[30]],h=[1]));p=a.pairs(r)
 X,ready=a.levels(r,p,query,np.array([999.]),'full')
 np.testing.assert_array_equal(ready,[[True,True,False]])
 assert X[0,2]==999. and np.isfinite(X[0,:2]).all() and (X[0,:2]!=999.).all()


def test_first_quarter_uses_validation_start_then_quarterly(monkeypatch):
 r=raw();query=pd.DataFrame(dict(ticker=['AFLT','AFLT'],date=pd.to_datetime(['2017-01-03','2017-04-03']),h=[1,1]));calls=[]
 def fit(p,cutoff,k):calls.append((cutoff,k));return cutoff
 monkeypatch.setattr(a,'fit',fit);monkeypatch.setattr(a,'predict',lambda q,m,k:np.ones(len(q)))
 a.levels(r,pd.DataFrame(),query,np.ones(2),'full')
 assert calls[:3]==[(pd.Timestamp('2016-01-01'),k) for k in a.K]
 assert calls[3:]==[(pd.Timestamp('2017-04-01'),k) for k in a.K]
 calls.clear();query['date']=pd.to_datetime(['2019-01-03','2019-04-03'])
 a.levels(r,pd.DataFrame(),query,np.ones(2),'T2019')
 assert calls[:3]==[(pd.Timestamp('2018-01-01'),k) for k in a.K]
 assert calls[3:]==[(pd.Timestamp('2019-04-01'),k) for k in a.K]


def test_missing_one_method_exact_baseline_and_zero_beta_only_for_it():
 p=pd.DataFrame(dict(w=[.25],f_harj=[2.],L=[4.],C=[1.1],M=[.9],D=[.4]));U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();p[a.BASE]=p.C*(p.M*U+p.D)
 X=np.array([[U[0]*2,U[0]*3,U[0]]]);ready=[True,True,False]
 for j in range(3):
  F,B,b=a.mixture(p,X,np.array([ready[j]]),j)
  assert not np.delete(b,j,axis=1).any()
  if ready[j]:assert b[0,j]>0 and F[0]!=p[a.BASE].iloc[0]
  else:assert not b.any() and F[0]==p[a.BASE].iloc[0] and B[0]==0
