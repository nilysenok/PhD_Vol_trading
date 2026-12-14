"""Dividend-only correction and original ordered DVCA variants."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit255',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi255_257.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def base():return pd.DataFrame({'C':[2.,2.],'D':[0.,5.],a.BASE:[48.,58.],'M':[3.,3.],'w':[.25,.25],'f_harj':[2.,2.],'L':[10.,10.],'state':[1,2]})

def test_agreement_fraction_and_bases_scaled_by_dividend_share():
 p=base();j=np.array([[0,0,0,0],[1,1,1,1]])
 c,phi,x=a.design(p,j,255);np.testing.assert_array_equal(c,[0,1]);np.testing.assert_array_equal(phi,[[1,0,0],[1,1,1]])
 np.testing.assert_allclose(x,phi*np.array([[0],[10/58]]))
 _,phi,_=a.design(p,j,256);np.testing.assert_allclose(phi[1],[1,10/58,(10/58)**2])
 _,phi,_=a.design(p,j,257);np.testing.assert_array_equal(phi,[[1,1,0],[1,0,1]])

def test_no_event_bitwise_previous_and_only_D_changes():
 p=base();result=a.apply(p,np.array([2.,2.]))
 assert result[0]==p[a.BASE].iloc[0]
 np.testing.assert_allclose(result[1],68.)
 np.testing.assert_allclose(a.apply(p,np.ones(2)),p[a.BASE])

def test_price_strictly_before_and_version_lifecycle():
 rows=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-06-01','2020-06-02','2020-06-03'])})
 prices=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-05-29','2020-06-01','2020-06-02','2020-06-03']),'close':[100.,200.,300.,400.]})
 events=pd.DataFrame({'ticker':['A'],'known':[pd.Timestamp('2020-06-02')],'stop':[pd.Timestamp('2020-06-03')],'record':[pd.Timestamp('2020-06-03')],'amount':[10.]})
 j=a.bank(rows,1,events,prices)
 np.testing.assert_array_equal(j[[0,2]],np.zeros((2,4)))
 # h1 from Jun2 predicts Jun3, while T+2 estimated gap is Jun2: no hit.
 np.testing.assert_array_equal(j,np.zeros((3,4)))
 price,obs=a.dvca.prior_prices(rows,prices);np.testing.assert_array_equal(price,[100,200,300]);assert (obs<rows.date).all()

def test_regression_uses_only_mature_target_with_fixed_query():
 p=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-01','2020-01-03']),'rv':[2.,8.],a.BASE:[1.,1.]})
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});X=np.array([[.1,.2,.3],[10.,20.,30.]]);Q=np.array([[.1,.2,.3]])
 B,b=a.core.regression(p,X,q,Q,5);z,c=a.core.regression(p.iloc[:1],X[:1],q,Q,5)
 np.testing.assert_array_equal(B,z);np.testing.assert_array_equal(b,c)
