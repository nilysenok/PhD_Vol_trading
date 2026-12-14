"""Independent continuous-network chronology, normalization and directed signs."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit420',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi420_422.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def test_pearson_sign_constants_and_separate_channel_weights():
 t=np.arange(252.);Y=np.column_stack([t,-t,np.ones(252)*1.1]);E=Y.copy()
 W=a.weights(Y,E,252,1,420)
 np.testing.assert_allclose(W,[[0,-1,0],[-1,0,0],[0,0,0]],rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(a.signal(W,np.array([10.,20.,30.])),[[0,20,10],[0,10,20],[0,0,30]])
 W=np.zeros((3,3));W[0,1]=1e-12
 assert a.signal(W,np.array([10.,20.,30.]))[0,0]==0
 W[0,1]=1.01e-12;assert a.signal(W,np.array([10.,20.,30.]))[0,0]==20

def test_partial_correlation_uses_full_R_diagonal_before_inverse():
 rng=np.random.default_rng(42);Y=rng.normal(size=(252,4));Y[:,1]+=.8*Y[:,0]
 R=np.corrcoef(Y,rowvar=False);P=np.linalg.inv(R+(17/252)*np.eye(4));expected=-P/np.sqrt(np.outer(np.diag(P),np.diag(P)));np.fill_diagonal(expected,0)
 np.testing.assert_allclose(a.weights(Y,Y,252,1,421),expected,rtol=1e-12,atol=1e-14)

def test_directed_response_i_uses_earlier_j_and_exact_horizon():
 rng=np.random.default_rng(51);j=rng.normal(size=252);h=5;E=np.column_stack([np.roll(j,h),j,rng.normal(size=252)])
 W=a.weights(E,E,252,h,422)
 np.testing.assert_allclose(W[0,1],1.,rtol=1e-12,atol=1e-14);assert abs(W[1,0])<.2
 assert not np.allclose(W,a.weights(E,E,252,1,422))


def test_y_weights_before_median_e_signal_after_median():
 rng=np.random.default_rng(0);Y=rng.normal(size=(253,3));Y+=np.linspace(0,20,253)[:,None]
 E=Y-np.median(Y,axis=1)[:,None]
 assert not np.allclose(a.weights(Y,E,252,1,420),a.weights(E,E,252,1,420))
 for n in (420,421,422):
  frame=a.daily(pd.DataFrame(Y),pd.DataFrame(E),5,n)
  expected=a.signal(a.weights(Y,E,252,5,n),E[252])
  np.testing.assert_allclose(frame[['x1','x2','x3']],expected,rtol=1e-12,atol=1e-14)
  np.testing.assert_array_equal(frame.x3,E[252])

def test_rv_complete_positive_previous22_and_unit_exclusion():
 dates=pd.date_range('2015-01-01',periods=50);U=['A','B','C'];rows=[]
 for i,d in enumerate(dates):
  for j,t in enumerate(U):rows.append(dict(ticker=t,date=d,rv=np.exp(i/100+j/10)))
 raw=pd.DataFrame(rows);raw.loc[raw.date.eq('2015-01-20'),'rv']=1e10
 Y,E=a.normalized(raw,U);assert pd.Timestamp('2015-01-20') not in Y.index
 complete=raw.loc[raw.date.ne('2015-01-20')].pivot(index='date',columns='ticker',values='rv')
 np.testing.assert_allclose(Y.iloc[0],np.log(complete.iloc[22]/complete.iloc[:22].median()),rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(E.median(axis=1),0,atol=1e-14)
 changed=raw.copy();changed.loc[changed.ticker.eq('B'),'rv']*=1000
 for left,right in zip((Y,E),a.normalized(changed,U)):np.testing.assert_allclose(left,right,rtol=1e-12,atol=1e-14)
 missing=raw.loc[~(raw.ticker.eq('A')&raw.date.eq('2015-01-25'))]
 assert pd.Timestamp('2015-01-25') not in a.normalized(missing,U)[0].index

def test_exact252_previous_current_excluded_and_full_h_average():
 rng=np.random.default_rng(42);dates=pd.date_range('2018-01-01',periods=254);Y=pd.DataFrame(rng.normal(size=(254,3)),index=dates,columns=['A','B','C']);E=Y.sub(Y.median(axis=1),axis=0)
 assert a.daily(Y.iloc[:252],E.iloc[:252],1,420).empty
 data=a.daily(Y.iloc[:253],E.iloc[:253],1,420);assert len(data)==3 and data.date.min()==dates[252]
 q=pd.DataFrame({'ticker':['A']*2,'date':[dates[252],dates[253]]});x,d=a.old.features(q,data,1)
 assert not x[0].any() and np.isnat(d[0]);assert d[1]==dates[252].to_datetime64()
 xx,dd=a.old.features(q,data,5);assert not xx.any() and dd[1]==dates[252].to_datetime64()


def test_future_mutation_with_fixed_queries():
 rng=np.random.default_rng(4);dates=pd.date_range('2018-01-01',periods=290);Y=pd.DataFrame(rng.normal(size=(290,3)),index=dates,columns=['A','B','C']);E=Y.sub(Y.median(axis=1),axis=0)
 query=pd.DataFrame({'ticker':['A'],'date':[dates[275]]});after=Y.copy();after.loc[after.index>=dates[275]]*=1000;EE=after.sub(after.median(axis=1),axis=0)
 for n in (420,421,422):
  x,d=a.old.features(query,a.daily(Y,E,5,n),5);y,e=a.old.features(query,a.daily(after,EE,5,n),5)
  np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,420)
