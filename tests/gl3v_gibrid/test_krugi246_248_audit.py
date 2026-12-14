"""Strict endpoints, full forecast units and future invariance."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit246',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi246_248.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def frame(rv):
 n=len(rv)
 return pd.DataFrame({'ticker':['A']*n,'tp':pd.date_range('2020-01-01',periods=n),'rv':rv,'C':[2.]*n,'M':[3.]*n,'L':[1.]*n,'f_harj':[2.]*n,'D':[5.]*n})

def test_full_endpoints_and_strict_equal_boundaries():
 p=frame([15,16,19,22,23])
 np.testing.assert_array_equal(a.signal(p,246),[-1,0,0,0,1])
 np.testing.assert_allclose(a.signal(p,247),[np.log(15/16),0,0,0,np.log(23/22)])

def test_endpoint_order_independent_of_model_order():
 p=frame([15,23]);q=p.copy();q[['L','f_harj']]=p[['f_harj','L']].to_numpy()
 for n in (246,247,248):np.testing.assert_array_equal(a.signal(p,n),a.signal(q,n))

def test_distance_and_width_clips():
 p=frame([1e-10,1e10]);np.testing.assert_array_equal(a.signal(p,247),[-2,2])
 p.C=1.;p.M=1.;p.D=0.;p.L=1.;p.f_harj=np.exp(10)
 np.testing.assert_array_equal(a.signal(p,248),[-2,2])

def test_fixed_queries_strict_target_and_no_current_excursion():
 p=frame([15,23,1e10]);q=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-03'])})
 for n in (246,247,248):
  x=a.features(p,q,n);np.testing.assert_array_equal(x[[0,2]],np.zeros((2,3)))
  np.testing.assert_array_equal(x,a.features(p.iloc[:2],q,n))
  np.testing.assert_allclose(x[1],a.signal(p.iloc[:2],n).mean())

def test_window_counts_observations_and_not_calendar_days():
 p=frame([15]+[23]*5);p.tp=pd.date_range('2020-01-01',periods=6,freq='7D')
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-03-01')]})
 np.testing.assert_allclose(a.features(p,q,246),[[1,4/6,4/6]])
