"""Strict signs, mature triples and frozen base contracts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit216',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi216_218.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def data(v):
 p=pd.DataFrame(v,columns=['a','b','e']);p['ticker']='A';p['tp']=pd.date_range('2020-01-01',periods=len(p));return p

def query(date):return pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp(date)]})

def test_zero_is_not_sign_and_first_has_no_predecessor():
 p=data([[1,0,-1],[2,1,-2],[-3,0,3]])
 np.testing.assert_allclose(a.features(p,query('2020-01-04'),216),[[2/3,0,-2/3]])
 np.testing.assert_allclose(a.features(p,query('2020-01-04'),217),[[-1,0,1]])
 np.testing.assert_array_equal(a.features(p,query('2020-01-02'),216),np.zeros((1,3)))

def test_previous_triple_outside_window_is_used():
 p=data(np.ones((23,3)))
 np.testing.assert_array_equal(a.features(p,query('2020-01-24'),216),np.ones((1,3)))
 np.testing.assert_array_equal(a.features(p,query('2020-01-24'),217),np.zeros((1,3)))

def test_sign_mean_times_absolute_median_not_median_of_signed_values():
 p=data([[1,-2,0],[10,3,0],[-100,4,0]])
 np.testing.assert_allclose(a.features(p,query('2020-01-04'),218),[[10/3,1,0]])

def test_near_zero_exact_product_no_tolerance():
 p=data([[1e-16,-1e-16,0],[1e-16,1e-16,0]])
 np.testing.assert_array_equal(a.features(p,query('2020-01-03'),216),[[5e-17,0,0]])
 np.testing.assert_array_equal(a.features(p,query('2020-01-03'),217),[[0,5e-17,0]])

def test_fixed_queries_exclude_current_and_future_targets():
 p=data([[1,2,3],[2,3,4],[-100,-100,-100]])
 q=query('2020-01-03')
 for n in (216,217,218):
  np.testing.assert_array_equal(a.features(p,q,n),a.features(p.iloc[:2],q,n))
  np.testing.assert_array_equal(a.features(p,query('2019-12-31'),n),np.zeros((1,3)))

def test_same_target_frozen_signs_and_date_order():
 sources={}
 for h,f,d in [(22,1.,'2020-01-01'),(5,np.nextafter(1.,2.),'2020-01-02'),(1,1.,'2020-01-03')]:
  sources[h]=pd.DataFrame({'ticker':['A'],'tp':[pd.Timestamp('2020-01-04')],'date':[pd.Timestamp(d)],'rv':[1.],a.BASE:[f]})
 p=a.old.triples(sources)
 assert p.a.iloc[0]>0 and p.b.iloc[0]<0 and p.e.iloc[0]==0

def test_training_maturity_with_immutable_queries_and_dividend():
 t=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-01-03']),'rv':[2.,8.],a.BASE:[1.,1.]})
 X=np.array([[1.,2.,3.],[100.,100.,100.]]);Q=np.array([[1.,2.,3.]]);q=query('2020-01-03')
 B,b=a.core.regression(t,X,q,Q,5);z,c=a.core.regression(t.iloc[:1],X[:1],q,Q,5)
 np.testing.assert_array_equal(B,z);np.testing.assert_array_equal(b,c)
 p=pd.DataFrame({'M':[3.],'w':[.25],'f_harj':[2.],'L':[10.],'D':[5.],'C':[2.]})
 np.testing.assert_allclose(a.old.old.forecast(p,[np.log(2)]),[106.])
