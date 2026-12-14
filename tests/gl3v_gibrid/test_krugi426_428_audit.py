from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked426',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi426_428.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def matched_inputs():
 early=pd.DataFrame(dict(ticker=list('ABCDE'),tp=pd.to_datetime(['2000-01-05']*5),date=pd.to_datetime(['2000-01-01','2000-01-04','2000-01-04','2000-01-01','2000-01-01']),rv=[np.exp(7)]*5,**{a.BASE:[1.]*5}))
 late=early.iloc[:4].copy();late.date=pd.to_datetime(['2000-01-04','2000-01-04','2000-01-03','2000-01-05']);late[a.BASE]=np.exp(3.)
 return early,late


def test_match_target_dates_strict_and_clips_missing_pair():
 early,late=matched_inputs();p=a.paired(early,late);assert p.ticker.tolist()==['A'];assert p.R.iloc[0]==2 and p.S.iloc[0]==2
 assert p.date_g.lt(p.date_1).all() and p.date_1.lt(p.u).all()
 bad=late.copy();bad.loc[0,'rv']=2.
 with pytest.raises(AssertionError):a.paired(early,bad)
 with pytest.raises(AssertionError):a.paired(pd.concat([early,early.iloc[:1]]),late)


def sample():return pd.DataFrame(dict(ticker=['A','A','A'],u=pd.to_datetime(['2000-01-05','2000-01-06','2000-01-07']),R=[1.,-1.,.5],S=[.8,.4,-.3]))


def test_manual_projection_regularizes_both_coefficients_and_no_current_pair():
 p=sample();alpha=1/np.sqrt(6);state=0.;expected=[]
 for i,row in p.iterrows():
  X=np.column_stack([np.ones(i),p.R.iloc[:i]]);S=p.S.iloc[:i].to_numpy();coef=np.linalg.inv(np.eye(2)+X.T@X)@X.T@S
  error=np.clip(row.S-np.dot([1.,row.R],coef),-2,2);state=(1-alpha)*state+alpha*error;expected.append(state)
 levels=a.level_matrix(p,5,428,['A','B']);np.testing.assert_allclose(levels.A,expected,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(levels.B,0.);assert levels.A.iloc[0]==alpha*.8


def test_revision_surprise_same_pairs_target_h_controls_memory():
 p=sample()
 for n,col in [(426,'R'),(427,'S')]:
  for h in (1,5,22):
   alpha=1/np.sqrt(1+h);state=0.;expected=[]
   for value in p[col]:state=(1-alpha)*state+alpha*value;expected.append(state)
   np.testing.assert_allclose(a.level_matrix(p,h,n,['A']).A,expected)


def test_projection_paper_specific_and_same_day_order_irrelevant():
 p=sample();b=p.copy();b.ticker='B';b.R=1.8;b.S=-1.5;both=pd.concat([p,b],ignore_index=True)
 expected=a.level_matrix(p,1,428,['A','B']);actual=a.level_matrix(both,1,428,['A','B']);np.testing.assert_array_equal(expected.A,actual.A)
 pd.testing.assert_frame_equal(actual,a.level_matrix(both.iloc[::-1],1,428,['A','B']),check_exact=True)
 with pytest.raises(AssertionError):a.level_matrix(pd.concat([p,p.iloc[:1]]),1,428,['A'])


def test_asof_clock_u_strict_zero_start_missing_updates_and_source_date():
 p=sample();levels=a.level_matrix(p,5,427,['A','B']);q=pd.DataFrame(dict(ticker=['A','A','B','A'],date=pd.to_datetime(['2000-01-05','2000-01-06','2000-01-07','2000-01-15'])))
 x,date=a.old.query_features(q,levels);np.testing.assert_array_equal(x[0],0.);assert pd.isna(date[0]);assert date[1]==np.datetime64('2000-01-05');assert date[3]==np.datetime64('2000-01-07');assert np.any(x[3]!=0) #No7-day filter in this card.
 #OwnB remains0; its other-paper median sees A's latest mature state.
 assert x[2,0]!=0 and x[2,1]==-x[2,0]


def test_future_pair_values_and_removal_do_not_affect_past_queries():
 p=sample();q=pd.DataFrame(dict(ticker=['A']*2,date=pd.to_datetime(['2000-01-06','2000-01-07'])));cut=pd.Timestamp('2000-01-07')
 for n in (426,427,428):
  first=a.old.query_features(q,a.level_matrix(p,5,n,['A','B']))
  for removal in (False,True):
   changed=p.copy()
   if removal:changed=changed.loc[changed.u.lt(cut)]
   else:changed.loc[changed.u.ge(cut),['R','S']]=[1.9,-1.9]
   second=a.old.query_features(q,a.level_matrix(changed,5,n,['A','B']))
   for x,y in zip(first,second):np.testing.assert_array_equal(x,y)
   assert np.any(first[0]!=0)


def test_second_stage_maturity_and_zero_empty_stream():
 empty=sample().iloc[:0];levels=a.level_matrix(empty,1,428,['A','B']);q=pd.DataFrame(dict(ticker=['A'],date=[pd.Timestamp('2000-01-05')]));x,d=a.old.query_features(q,levels);np.testing.assert_array_equal(x,0.);assert pd.isna(d[0])
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.random.default_rng(42).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp.ge(cut),'rv']=1e10;mask=p.date.le(cut)
 for k in (5,22,63):
  for x,y in zip(a.old.slopes.regression(p,X,k),a.old.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])
