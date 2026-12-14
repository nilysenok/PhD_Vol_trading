"""Raw RV windows, separate clipping, lagged moments and pooled shrinkage."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit171',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi171_173.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def raw(papers=12,days=33):
 return pd.DataFrame([dict(ticker=f'S{i}',date=pd.Timestamp('2018-01-01')+pd.Timedelta(days=d),rv=1.) for i in range(papers) for d in range(days)])


def test_minimum_32_prior_positive_rows_and_twelve_market_papers():
 assert a.normalize(raw(days=32)).empty
 assert a.normalize(raw(papers=11)).empty
 p=a.normalize(raw());assert len(p)==12
 assert p.date.eq(pd.Timestamp('2018-02-02')).all()
 np.testing.assert_array_equal(p[['r','m','u']],np.zeros((12,3)))


def test_previous_63_raw_rows_are_not_63_positive_observations():
 p=raw(days=65);p.loc[p.date.between('2018-02-02','2018-03-05'),'rv']=0.
 #Current last row has only31 positives among previous63 although32 exist in all prior history.
 assert not a.normalize(p).date.eq(pd.Timestamp('2018-03-06')).any()


def test_r_and_market_are_clipped_before_subtraction():
 p=raw();last=p.date.max();p.loc[p.date.eq(last),'rv']=np.exp(4)
 p.loc[p.date.eq(last)&p.ticker.eq('S0'),'rv']=np.exp(6)
 q=a.normalize(p)
 np.testing.assert_array_equal(q.r,np.full(12,2.));np.testing.assert_array_equal(q.m,np.full(12,2.));np.testing.assert_array_equal(q.u,np.zeros(12))


def test_moments_previous_available_row_and_asymmetric_coordinates():
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-10']),
 'r':[2.,-1.,1.],'m':[1.,.5,-1.],'u':[1.,-1.5,2.]})
 lag=a.moments(p,172)[['v1','v2','v3']].to_numpy()
 np.testing.assert_allclose(lag,[[0,0,0],[-1.5,-1.5,.5],[-3,1,1.5]])
 asym=a.moments(p,173)[['v1','v2','v3']].to_numpy()
 np.testing.assert_allclose(asym,[[1,0,2],[0,2.25,0],[4,0,0]])


def test_last_22_and_252_available_observations_and_strict_date():
 p=pd.DataFrame({'ticker':['A']*260,'date':pd.date_range('2020-01-01',periods=260),'r':np.sqrt(np.arange(1,261)/100),'m':0.,'u':np.sqrt(np.arange(1,261)/100)})
 q=pd.DataFrame({'ticker':['A','A','A','B'],'date':[p.date.min(),p.date.iloc[21],p.date.max()+pd.Timedelta(days=1),p.date.max()]})
 out=a.features(p,q,171)
 np.testing.assert_allclose(out[:2],0,atol=1e-15)
 np.testing.assert_allclose(out[2],[np.mean(np.arange(239,261)/100)-np.mean(np.arange(9,261)/100),0,0],atol=1e-14)
 np.testing.assert_array_equal(out[3],np.zeros(3))


def test_full_matrix_off_diagonal_and_cold_paper_shrinkage():
 h=pd.DataFrame({'ticker':['A'],'tp':[pd.Timestamp('2020-01-02')],'rv':[2.],'H152_P22':[1.]})
 X=np.array([[1.,1.,0.]]);q=pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-01-03','2020-01-03'])});Q=np.array([[1.,1.,0.],[1.,0.,0.]])
 B,b=a.regression(h,X,q,Q,5)
 np.testing.assert_allclose(b,[[24/133,24/133,0],[1/19,1/19,0]],atol=1e-15)
 np.testing.assert_allclose(B,[48/133,1/19],atol=1e-15)


def test_future_training_deletion_preserves_immutable_queries():
 h=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-02-02']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 X=np.array([[1.,1.,0.],[100.,100.,100.]])
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});Q=np.array([[1.,1.,0.]])
 one=a.regression(h,X,q,Q,5);two=a.regression(h.iloc[:1],X[:1],q,Q,5)
 for x,y in zip(one,two):np.testing.assert_array_equal(x,y)
 q.date=pd.Timestamp('2020-01-02');B,b=a.regression(h,X,q,Q,5)
 np.testing.assert_array_equal(B,[0.]);np.testing.assert_array_equal(b,np.zeros((1,3)))


def test_raw_future_deletion_preserves_known_normalization_and_features():
 p=raw(days=350);p.loc[p.date.dt.day.eq(10),'rv']=5.
 date=pd.Timestamp('2018-10-01');q=pd.DataFrame({'ticker':['S0'],'date':[date]})
 changed=p.copy();changed.loc[changed.date.ge(date),'rv']*=1e6
 for n in (171,172,173):
  own=a.features(a.normalize(p),q,n)
  np.testing.assert_array_equal(own,a.features(a.normalize(changed),q,n))
  np.testing.assert_array_equal(own,a.features(a.normalize(p.loc[p.date.lt(date)]),q,n))
