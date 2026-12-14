"""Complete panels, relative ranks, leave-one-out median and strict dates."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit222',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi222_224.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B','C')

def panel(values):
 rows=[]
 for d,v in enumerate(values):
  for ticker,rv in zip(U,v):rows.append(dict(ticker=ticker,tp=pd.Timestamp('2020-01-01')+pd.Timedelta(days=d),rv=rv,H152_P22=1.))
 return pd.DataFrame(rows)

def test_complete_dates_and_duplicate_rejected():
 p=panel([[1,2,3],[2,2,2]]).drop(index=1)
 assert len(a.relative(p,222,U))==1
 with pytest.raises(ValueError):a.relative(pd.concat([p,p.iloc[:1]]),222,U)

def test_relative_mean_rank_ties_and_leave_own_out():
 p=panel([[1,1,4]])
 np.testing.assert_allclose(a.relative(p,222,U),[[.5,.5,2.]])
 np.testing.assert_allclose(a.relative(p,223,U),[[.75,.75,1.5]])
 np.testing.assert_allclose(a.relative(p,224,U),[[.4,.4,4.]])

def test_clip_before_window_and_normalize_log_all_papers():
 p=panel([[.001,1,1000],[1,1,1]])
 q=pd.DataFrame({'ticker':list(U),'date':[pd.Timestamp('2020-01-03')]*3})
 N,V,B=a.correction(p,q,224,5,U)
 np.testing.assert_array_equal(N,[2,2,2])
 r=a.relative(p,224,U).to_numpy();expected=(22+r.sum(axis=0))/24
 np.testing.assert_allclose(V,expected);np.testing.assert_allclose(B,np.log(expected)-np.log(expected).mean())
 np.testing.assert_allclose(B.sum(),0.,atol=1e-15)

def test_strict_maturity_cold_start_and_window_after_maturity():
 p=panel([[1,2,3],[3,2,1],[100,1,1]])
 q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-03'])})
 for n in (222,223,224):
  N,V,B=a.correction(p,q,n,1,U);assert N[0]==0 and V[0]==1 and B[0]==0
  expected=a.correction(p.iloc[:6],q,n,1,U)
  for x,y in zip((N,V,B),expected):np.testing.assert_array_equal(x,y)
  assert N[1]==1

def test_dividend_is_unchanged():
 p=pd.DataFrame({'M':[3.],'w':[.25],'f_harj':[2.],'L':[10.],'D':[5.],'C':[2.]})
 np.testing.assert_allclose(a.old.old.old.forecast(p,[np.log(2)]),[106.])
