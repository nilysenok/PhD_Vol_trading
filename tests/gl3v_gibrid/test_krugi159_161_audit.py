"""Complete maturity vectors, fixed origin features and separate-paper ridge."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit159',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi159_161.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
 rows=[]
 for day in range(1,8):
  for i,ticker in enumerate(a.UNIVERSE):
   rows.append(dict(ticker=ticker,date=pd.Timestamp('2019-12-01')+pd.Timedelta(days=day),tp=pd.Timestamp('2020-01-01')+pd.Timedelta(days=day),rv=np.exp(day/10+i/100),H152_P22=1.))
 return pd.DataFrame(rows)


def test_last_five_complete_target_vectors_and_self_coordinate():
 h=sample();q=pd.DataFrame({'ticker':[a.UNIVERSE[0]],'date':[pd.Timestamp('2020-01-09')]})
 f=a.features(h,q,159)
 #Completed Jan2..8, retain Jan4..8 corresponding day3..7.
 expected=np.mean(np.arange(3,8)/10)+np.arange(17)/100;expected[0]=0
 np.testing.assert_allclose(f[0],expected,atol=1e-15)
 q['date']=pd.Timestamp('2020-01-02')
 np.testing.assert_array_equal(a.features(h,q,159),np.zeros((1,17)))


def test_incomplete_date_is_excluded_before_last_five_selection():
 h=sample();q=pd.DataFrame({'ticker':[a.UNIVERSE[0]],'date':[pd.Timestamp('2020-01-09')]})
 h=h.loc[~((h.tp==pd.Timestamp('2020-01-08'))&(h.ticker==a.UNIVERSE[-1]))]
 f=a.features(h,q,159)
 expected=np.mean(np.arange(2,7)/10)+np.arange(17)/100;expected[0]=0
 np.testing.assert_allclose(f[0],expected,atol=1e-15)


def test_relative_coordinates_include_own_and_positive_transform():
 h=sample();h.rv=np.exp(np.tile(np.linspace(-1,1,17),7));q=pd.DataFrame({'ticker':[a.UNIVERSE[-1]],'date':[pd.Timestamp('2020-01-09')]})
 f=a.features(h,q,160)
 np.testing.assert_allclose(f[0],np.linspace(-1,1,17),atol=1e-15);assert f[0,-1]>0
 positive=a.features(h,q,161)[0]
 assert positive[-1]==0 and np.all(positive[:8]==0) and positive[-2]>0


def test_future_h1_deletion_keeps_queries_fixed():
 h=sample();q=pd.DataFrame({'ticker':[a.UNIVERSE[0]],'date':[pd.Timestamp('2020-01-05')]})
 future=h.tp.ge(q.date.iloc[0]);changed=h.copy();changed.loc[future,'rv']*=1e6
 for n in (159,160,161):
  np.testing.assert_array_equal(a.features(h,q,n),a.features(changed,q,n))
  np.testing.assert_array_equal(a.features(h,q,n),a.features(h.loc[~future],q,n))


def test_ridge_hand_case_maturity_and_paper_separation():
 h=pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-01']),'tp':pd.to_datetime(['2020-01-02','2020-01-02']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 X=np.array([[1.,0.],[1.,0.]])
 q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-02','2020-01-03'])});Q=np.array([[1.,0.],[1.,0.]])
 np.testing.assert_allclose(a.ridge(h,X,q,Q,5),[0.,1/6],atol=1e-15)
 changed=h.copy();changed.loc[changed.ticker.eq('B'),'rv']=1e10
 np.testing.assert_array_equal(a.ridge(h,X,q,Q,5),a.ridge(changed,X,q,Q,5))


def test_response_and_output_clips_are_different():
 h=pd.DataFrame({'ticker':['A'],'tp':[pd.Timestamp('2020-01-02')],'rv':[100.],'H152_P22':[1.]})
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]})
 X=np.array([[1.]])
 np.testing.assert_allclose(a.ridge(h,X,q,X,.01),[np.log(2)])
 h.rv=.001
 np.testing.assert_allclose(a.ridge(h,X,q,X*10,.01),[-np.log(2)])


def test_training_future_deletion_with_immutable_queries():
 h=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-02-02']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 X=np.array([[1.],[100.]])
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});Q=np.array([[2.]])
 np.testing.assert_array_equal(a.ridge(h,X,q,Q,5),a.ridge(h.iloc[:1],X[:1],q,Q,5))


def test_log_error_clip_precedes_vector_averaging():
 h=sample();first=h.tp.min()
 h.loc[h.tp.eq(first)&h.ticker.eq(a.UNIVERSE[1]),'rv']=np.exp(10)
 h.loc[h.tp.eq(first)&h.ticker.eq(a.UNIVERSE[2]),'rv']=np.exp(-10)
 q=pd.DataFrame({'ticker':[a.UNIVERSE[0]],'date':[pd.Timestamp('2020-01-03')]})
 f=a.features(h,q,159)
 assert f[0,1]==2. and f[0,2]==-2.
