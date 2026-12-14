"""Independent exact ranks, historical maturity and separate query/history tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit486',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi486_488.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample():
 p=pd.DataFrame({'ticker':['A']*4+['B']*4,'tp':list(pd.date_range('2000-01-02',periods=4,freq='2D'))*2});X=np.array([[1.,2.,3.],[2.,1.,3.],[4.,5.,3.],[8.,9.,3.],[100.,200.,300.],[200.,100.,300.],[400.,500.,300.],[800.,900.,300.]])
 return p,X

def test_exact_480_binary64_order_before_compression():
 rng=np.random.default_rng(42);p=pd.DataFrame({'f_harj':np.exp(rng.normal(size=100)),'w':rng.uniform(size=100),'L':np.exp(rng.normal(size=100)),'M':np.exp(rng.normal(size=100)),'C':np.exp(rng.normal(size=100)),'D':np.exp(rng.normal(size=100))});p[a.BASE]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)+p.D)
 np.testing.assert_array_equal(a.levels(p),a.previous.design(p)[0]);assert a.levels(p).dtype==np.float64


def test_mean_last_and_rank_against_hand_counts_strict_tp():
 p,X=sample();q=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2000-01-02','2000-01-03','2000-01-05'])});Q=np.array([[5.,4.,3.]]*3)
 expected={486:[[0,0,0],[4,2,0],[3.5,2.5,0]],487:[[0,0,0],[4,2,0],[3,3,0]],488:[[0,0,0],[.5,.5,0],[2/3,2/3,0]]}
 for n in a.RULES:
  x,d=a.surprise(p,X,q,Q,n);np.testing.assert_array_equal(x,expected[n]);assert np.isnat(d[0]) and d[1]==np.datetime64('2000-01-02') and d[2]==np.datetime64('2000-01-04')


def test_exact_ties_and_adjacent_binary64_not_rounded():
 p=pd.DataFrame({'ticker':['A']*3,'tp':pd.date_range('2000-01-01',periods=3)});near=np.array([np.nextafter(1.,-np.inf),1.,np.nextafter(1.,np.inf)]);X=np.repeat(near[:,None],3,axis=1);q=pd.DataFrame({'ticker':['A']*2,'date':pd.to_datetime(['2000-01-05']*2)});Q=np.array([[1.]*3,[near[-1]]*3]);out,_=a.surprise(p,X,q,Q,488);np.testing.assert_array_equal(out,[[0]*3,[.5]*3])


def test_row_permutation_separate_papers_and_no_second_compression():
 p,X=sample();q=pd.DataFrame({'ticker':['A','B','NEW'],'date':pd.to_datetime(['2000-01-06']*3)});Q=np.array([[5.,4.,3.],[500.,400.,300.],[1e10]*3]);order=np.array([6,0,7,3,2,4,1,5])
 for n in a.RULES:
  x,d=a.surprise(p,X,q,Q,n);y,e=a.surprise(p.iloc[order].reset_index(drop=True),X[order],q,Q,n);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);np.testing.assert_array_equal(x[-1],0.)
  only=p.ticker.eq('A').to_numpy();v,_=a.surprise(p.loc[only].reset_index(drop=True),X[only],q.iloc[:1],Q[:1],n);np.testing.assert_array_equal(v,x[:1])
  if n in (486,487):assert np.any(abs(x)>1)


def test_fixed_queries_future_history_change_and_delete():
 p,X=sample();cut=pd.Timestamp('2000-01-05');q=pd.DataFrame({'ticker':['A','B'],'date':[cut]*2});Q=np.array([[5.,4.,3.],[500.,400.,300.]]);future=p.tp>=cut;changed=X.copy();changed[future]*=1e6;past=~future
 for n in a.RULES:
  x,d=a.surprise(p,X,q,Q,n)
  y,e=a.surprise(p,changed,q,Q,n);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)
  y,e=a.surprise(p.loc[past].reset_index(drop=True),X[past],q,Q,n);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_rank_is_monotone_scale_free_and_duplicate_tp_rejected():
 p,X=sample();q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2000-01-09'])});Q=np.array([[5.,4.,3.]])
 x,d=a.surprise(p,X,q,Q,488);y,e=a.surprise(p,X*8+16,q,Q*8+16,488);np.testing.assert_array_equal(x,y)
 with pytest.raises(AssertionError,match='One historical row'):a.surprise(pd.concat([p,p.iloc[:1]],ignore_index=True),np.vstack([X,X[:1]]),q,Q,488)


def test_outer_regression_matured_tp_strictly_less_than_query():
 p=pd.DataFrame({'ticker':['A']*8,'date':pd.date_range('2000-01-01',periods=8),'tp':pd.date_range('2000-01-02',periods=8),'rv':np.linspace(.5,2.,8),'F':np.ones(8)});X=np.random.default_rng(2).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])


def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,486)
