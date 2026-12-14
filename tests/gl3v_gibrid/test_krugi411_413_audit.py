from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked411',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi411_413.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[str(i) for i in range(17)]

def sample():return pd.DataFrame(dict(ticker=['0','1','0','0'],tp=pd.to_datetime(['2019-01-02','2019-01-03','2019-01-04','2019-01-05']),rv=[3.,.5,2.,5.],H152_P22=[1.]*4))

def test_update_sequence_unique_and_initial_zero():
 p=sample();alpha=1/np.sqrt(2);m=a.level_matrix(p,1,411,U);state=0.
 for date,z in [('2019-01-02',3.),('2019-01-04',2.),('2019-01-05',5.)]:
  state=(1-alpha)*state+alpha*(z-1)/(z+1);assert m.loc[date,'0']==state
 assert m.loc['2019-01-03','0']==m.loc['2019-01-02','0'];np.testing.assert_array_equal(m[[str(i) for i in range(2,17)]],0.)
 pd.testing.assert_frame_equal(m,a.level_matrix(pd.concat([p,p.iloc[[0]]]),1,411,U),check_exact=True)
 bad=pd.concat([p,p.iloc[[0]].assign(rv=9.)])
 with pytest.raises(AssertionError):a.level_matrix(bad,1,411,U)

def test_feedback_and_target_alpha():
 p=sample();m=a.level_matrix(p,5,412,U);alpha=1/np.sqrt(6);state=0.
 for date,z in [('2019-01-02',3.),('2019-01-04',2.),('2019-01-05',5.)]:
  ratio=z*np.exp(-state);state=(1-alpha)*state+alpha*(ratio-1)/(ratio+1);assert m.loc[date,'0']==state
 pd.testing.assert_frame_equal(a.level_matrix(p,1,412,U),a.level_matrix(p,1,413,U),check_exact=True)
 assert not np.array_equal(a.level_matrix(p,5,412,U),a.level_matrix(p,1,412,U))

def test_strict_first_dates_global_ffill_and_no_stale_cut():
 m=a.level_matrix(sample(),1,412,U);q=pd.DataFrame(dict(ticker=['0']*4,date=pd.to_datetime(['2019-01-02','2019-01-03','2019-01-04','2019-02-20'])))
 x,d=a.query_features(q,m);np.testing.assert_array_equal(x[0],0.);assert pd.isna(d[0]);assert d[2]==np.datetime64('2019-01-03');assert np.any(x[-1]!=0) and d[-1]==np.datetime64('2019-01-05')
 #Own paper has no update on Jan3, but matrix source_date advances globally and own L carries.
 assert x[1,1]==x[2,1]

def test_excludes_self_and_interaction():
 m=pd.DataFrame([np.arange(17.)],index=pd.to_datetime(['2019-01-01']),columns=U);q=pd.DataFrame(dict(ticker=['0','8','16'],date=pd.to_datetime(['2019-01-02']*3)))
 x,d=a.query_features(q,m)
 for j,ticker in enumerate(q.ticker):
  own=int(ticker);common=np.median(np.delete(np.arange(17.),own));assert x[j,0]==common and x[j,1]==own-common and x[j,2]==common*(own-common)

def test_future_targets_do_not_change_query_state():
 p=sample();q=pd.DataFrame(dict(ticker=['0','1'],date=pd.to_datetime(['2019-01-04']*2)));other=p.copy();other.loc[other.tp.ge('2019-01-04'),'rv']=1e10
 for n in (411,412,413):
  x,d=a.query_features(q,a.level_matrix(p,5,n,U));y,e=a.query_features(q,a.level_matrix(other,5,n,U));np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)

def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
