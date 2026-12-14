"""Linear quantiles, strict tails and centered mature h1 panels."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit252',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi252_254.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B','C')

def panel(count=24):
 rows=[]
 for day in range(count):
  for ticker,z in zip(U,[day/20,0.,-.1]):rows.append(dict(ticker=ticker,tp=pd.Timestamp('2020-01-01')+pd.Timedelta(days=day),rv=np.exp(z),H152_P22=1.))
 return pd.DataFrame(rows)

def test_linear_quantiles_axis_and_coordinate_centering():
 v=np.column_stack([np.arange(22),np.zeros(22),np.arange(22)*2])
 x=a.window_features(v,252)
 uncenter=np.array([[10.5,16.8,3.15],[0,0,0],[21,33.6,6.3]])
 np.testing.assert_allclose(x,uncenter-uncenter.mean(axis=0),atol=1e-14)
 np.testing.assert_allclose(x.mean(axis=0),0.,atol=1e-14)

def test_asymmetries_and_strict_zero_width_fences():
 v=np.zeros((22,3));v[-1,0]=1.;v[-1,1]=-1.
 expected=np.array([[1/22,0,1/22],[0,1/22,1/22],[0,0,0.]])
 np.testing.assert_allclose(a.window_features(v,254),expected-expected.mean(axis=0))
 np.testing.assert_array_equal(a.window_features(np.zeros((22,3)),254),np.zeros((3,3)))
 np.testing.assert_allclose(a.window_features(np.column_stack([np.arange(22)]*3),253),0.,atol=1e-14)

def test_common_level_removed_without_clipping():
 p=panel(2);p.rv*=np.exp(10)
 dates,v=a.complete(p,U);_,ordinary=a.complete(panel(2),U)
 np.testing.assert_allclose(v,ordinary,atol=1e-14)
 p=panel(2);p.loc[p.ticker.eq('A'),'rv']=np.exp(10)
 assert a.complete(p,U)[1][:,0].min()>2

def test_twenty_two_dates_strict_maturity_and_future_drop():
 p=panel();q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-22','2020-01-23'])})
 for n in (252,253,254):
  x=a.features(p,q,n,U);np.testing.assert_array_equal(x[0],np.zeros(3))
  np.testing.assert_array_equal(x,a.features(p.iloc[:66],q,n,U))

def test_complete_dates_before_window_and_duplicate_rejected():
 p=panel().drop(index=0);dates,v=a.complete(p,U)
 assert len(dates)==23 and dates[0]==pd.Timestamp('2020-01-02')
 with pytest.raises(ValueError):a.complete(pd.concat([p,p.iloc[:1]]),U)
