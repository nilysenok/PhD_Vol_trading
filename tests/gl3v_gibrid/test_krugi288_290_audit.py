"""Fixed peers, binary message presence, maturity and inclusive windows."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit288',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi288_290.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B','C')

def records():
 return pd.DataFrame([dict(ticker=t,isin=t,ref=r,id=str(i),time=d+'T12:00:00',known=pd.Timestamp(d),plan=pd.Timestamp('2020-07-01'),code='MEET',status=status) for t,r,i,d,status in [('A','1',1,'2020-06-01','plan'),('A','1',2,'2020-06-02','plan'),('B','2',3,'2020-06-01','plan'),('B','2',4,'2020-06-02','cancel')]])

def query(date='2020-06-02',tickers=('A','B','C')):return pd.DataFrame({'ticker':tickers,'date':[pd.Timestamp(date)]*len(tickers)})

def test_fixed_universe_and_own_excluded_from_peers():
 r=records();x=a.features(query(),r,288,U)
 np.testing.assert_array_equal(x[:,0],[.5,.5,0])
 np.testing.assert_array_equal(a.features(query(tickers=('A',)),r,288,U),x[:1])

def test_repeat_and_union_binary_across_message_types():
 r=records();np.testing.assert_array_equal(a.features(query(),r,289,U)[:,0],[0,0,0])
 repeated=pd.concat([r,pd.DataFrame([dict(ticker='B',isin='B',ref='3',id=str(i),time=d+'T13:00:00',known=pd.Timestamp(d),plan=pd.Timestamp('2020-07-01'),code='MEET',status='plan') for i,d in [(5,'2020-06-01'),(6,'2020-06-02')]])],ignore_index=True)
 np.testing.assert_array_equal(a.features(query(),repeated,289,U)[:,0],[.5,.5,0])
 np.testing.assert_array_equal(a.features(query(),r,290,U)[:,0],[.5,.5,1.])
 more=r.copy();more.loc[len(more)]=dict(ticker='B',isin='B',ref='3',id='5',time='2020-06-02T13:00:00',known=pd.Timestamp('2020-06-02'),plan=pd.Timestamp('2020-07-01'),code='MEET',status='plan')
 np.testing.assert_array_equal(a.features(query(),more,290,U),a.features(query(),r,290,U))

def test_future_drop_with_fixed_queries():
 r=records();q=query('2020-06-01')
 for n in (288,289,290):np.testing.assert_array_equal(a.features(q,r,n,U),a.features(q,r.loc[r.known.le('2020-06-01')],n,U))

def test_inclusive_windows_no_leak_after_twenty_one_days():
 r=records().iloc[:1];r.ticker='B';r['isin']='B'
 for age,col in [(0,0),(2,0),(3,1),(7,1),(8,2),(21,2)]:
  q=query((pd.Timestamp('2020-06-01')+pd.Timedelta(days=age)).strftime('%Y-%m-%d'),('A',))
  expected=np.zeros((1,3));expected[0,col]=.5
  np.testing.assert_array_equal(a.features(q,r,290,U),expected)
 np.testing.assert_array_equal(a.features(query('2020-06-23',('A',)),r,290,U),np.zeros((1,3)))

def test_same_known_dedup_before_first_repeat():
 r=records().iloc[:1];second=r.copy();second.id='2';second.time='2020-06-01T13:00:00';second.status='cancel'
 p=pd.concat([r,second],ignore_index=True)
 np.testing.assert_array_equal(a.features(query('2020-06-01'),p,288,U),np.zeros((3,3)))
 np.testing.assert_array_equal(a.features(query('2020-06-01'),p,290,U)[:,0],[0,.5,.5])
