"""Independent complete-universe meeting risk and strictly prior pair weights."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit372',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi372_374.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
U=('A','B','C')
def plans():return pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-01-03']*2),'known':pd.to_datetime(['2020-01-01']*2),'plan':pd.to_datetime(['2020-01-04','2020-01-06'])})
def query(tickers=('A',)):return pd.DataFrame({'ticker':tickers,'date':pd.to_datetime(['2020-01-03']*len(tickers))})
def test_calendar_weekend_plan_three_channels():
 p=plans();origin=pd.Timestamp('2020-01-03')
 for pf,j in [('2020-01-03',0),('2020-01-06',1),('2020-01-07',2)]:
  x=a.flags_for_pair(origin,pd.Timestamp(pf),p,U);expected=np.zeros((3,3));expected[:2,j]=1
  np.testing.assert_array_equal(x,expected)
def test_own_exclusion_and_missing_evaluation_peers():
 q=query();pf=np.array(['2020-01-06'],dtype='datetime64[ns]');p=plans()
 x,_=a.features(q,pf,p,372,universe=U);np.testing.assert_array_equal(x,[[0,.5,0]])
 without_own=p.loc[p.ticker.ne('A')];same,_=a.features(q,pf,without_own,372,universe=U);np.testing.assert_array_equal(x,same)
 all_query=query(U);full,_=a.features(all_query,np.repeat(pf,3),p,372,universe=U)
 np.testing.assert_array_equal(x,full[:1])
 # B need not have an evaluation row to contribute to A.
 assert len(q)==1 and x[0,1]>.0

def test_distinct_PF_for_same_origin_and_duplicate_plans_OR():
 q=query(('A','A'));pf=np.array(['2020-01-03','2020-01-07'],dtype='datetime64[ns]')
 p=pd.concat([plans(),plans()],ignore_index=True);x,_=a.features(q,pf,p,372,universe=U)
 np.testing.assert_array_equal(x,[[.5,0,0],[0,0,.5]])

def test_strict_network_history_and_exclusion_of_last_full_day():
 rng=np.random.default_rng(42);dates=pd.date_range('2019-01-01',periods=90)
 table=pd.DataFrame(rng.integers(0,2,size=(90,3)),index=dates,columns=U)
 origin=dates[70]+pd.Timedelta(hours=0);q=pd.DataFrame({'ticker':['A'],'date':[origin]})
 p=plans().iloc[:0];p=pd.DataFrame({'ticker':['B'],'date':[origin],'known':[dates[0]],'plan':[origin]})
 for n in (373,374):
  w=a.weights_from_labels(table,n)
  changed=table.copy();changed.iloc[69:]=1-changed.iloc[69:]
  ww=a.weights_from_labels(changed,n)
  np.testing.assert_array_equal(w[69],ww[69])
  x,date=a.features(q,np.array([origin.to_datetime64()]),p,n,dates,w,U)
  y,dd=a.features(q,np.array([origin.to_datetime64()]),p,n,dates,ww,U)
  np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(date,dd);assert date[0]==dates[69].to_datetime64()

def test_network_normalization_and_no_date_or_strength():
 dates=pd.DatetimeIndex(['2020-01-01']);w=np.zeros((1,3,3));w[0,0,1]=.2;w[0,0,2]=.6
 p=plans();pf=np.array(['2020-01-06'],dtype='datetime64[ns]')
 x,_=a.features(query(),pf,p,373,dates,w,U);np.testing.assert_array_equal(x,[[0,.25,0]])
 x,_=a.features(query(),pf,p,373,dates,np.zeros_like(w),U);assert not x.any()
 q=query();q.date=pd.Timestamp('2019-12-31');x,date=a.features(q,pf,p,373,dates,w,U);assert not x.any() and np.isnat(date[0])

def test_future_active_rows_cannot_affect_current_queries():
 p=plans();future=p.copy();future.date+=pd.Timedelta(days=30);future.known=future.date;future.plan=future.date
 pf=np.array(['2020-01-06'],dtype='datetime64[ns]')
 first,_=a.features(query(),pf,p,372,universe=U)
 changed,_=a.features(query(),pf,pd.concat([p,future]),372,universe=U);np.testing.assert_array_equal(first,changed)

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Real audit waits'):a.forecasts('full',1,372)
