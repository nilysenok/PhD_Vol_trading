"""Peer exclusion, scale, complete-date rolling and strict maturity."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit234',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi234_236.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B','C')

def panel(count=24):
 rows=[]
 for day in range(count):
  for ticker,risk in zip(U,[1.,2.,4.]):
   rows.append(dict(ticker=ticker,tp=pd.Timestamp('2020-01-01')+pd.Timedelta(days=day),rv=risk,H152_P22=1.,f_harj=1.,L=1.,state=0))
 return pd.DataFrame(rows)

def test_zero_scale_equal_weights_excluding_own():
 np.testing.assert_array_equal(a.peer_mean([[0,0,0]],[[1,2,4]]),[[3,2.5,1.5]])

def test_distance_scale_and_symmetric_weights():
 value=a.peer_mean([[0,0,10]],[[1,2,4]])
 w=np.exp(-2)
 np.testing.assert_allclose(value, [[(2+4*w)/(1+w),(1+4*w)/(1+w),1.5]])

def test_twenty_two_complete_dates_and_strict_query():
 p=panel();q=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-22','2020-01-23'])})
 for n in (234,235,236):
  Q,G,B=a.correction(p,q,n,5,U)
  np.testing.assert_array_equal(Q[:2],[1,1]);np.testing.assert_array_equal(G[:2],[1,1]);np.testing.assert_array_equal(B[:2],[0,0])
  np.testing.assert_allclose([Q[2],G[2]],[3,7/3])
  for x,y in zip((Q,G,B),a.correction(p.iloc[:66],q,n,5,U)):np.testing.assert_array_equal(x,y)

def test_complete_dates_dropped_before_rolling_and_duplicates_rejected():
 p=panel().drop(index=0)
 dates,Q,G=a.history_table(p,234,U)
 assert len(dates)==23 and dates[0]==pd.Timestamp('2020-01-02')
 np.testing.assert_array_equal(Q[:21],np.ones((21,3)))
 with pytest.raises(ValueError):a.history_table(pd.concat([p,p.iloc[:1]]),234,U)

def test_clip_errors_before_average_and_sixty_three_dates():
 p=panel(64);p.loc[p.ticker.eq('B'),'rv']=1.
 p.loc[p.ticker.eq('B')&p.tp.eq(pd.Timestamp('2020-01-01')),'rv']=1000.
 dates,Q,G=a.history_table(p,234,U)
 np.testing.assert_allclose(Q[-1,0],2.5)
 np.testing.assert_allclose(G[-1],2.)
 np.testing.assert_allclose(Q[-2,0],(1+7/63+4)/2)
