"""Current beta, independent peers and completed h1 target dates."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit240',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi240_242.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B','C')

def panel(count=24):
 rows=[]
 for day in range(count):
  for ticker,u in zip(U,[.1*(day%3+1),.2,.3]):
   rows.append(dict(ticker=ticker,tp=pd.Timestamp('2020-01-01')+pd.Timedelta(days=day),rv=np.exp(u),H152_P22=1.))
 return pd.DataFrame(rows)

def test_current_beta_applied_to_all_past_residuals():
 p=panel();q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-25')]})
 table=a.complete(p,U).to_numpy();market=(table.sum(axis=1)[:,None]-table)/2
 beta=np.sum(table*market,axis=0)/(5+np.sum(market**2,axis=0))
 for n in (240,241,242):
  x,b=a.features(p,q,n,U);np.testing.assert_allclose(b,[beta[0]])
  for j,k in enumerate((5,22,63)):
   u=table[-k:,0];m=market[-k:,0]
   expected=(u-beta[0]*m) if n==240 else beta[0]*m if n==241 else (u-beta[0]*m)*m
   np.testing.assert_allclose(x[0,j],expected.mean())

def test_exclude_own_market_and_clip_log_errors():
 p=panel(1);p.loc[p.ticker.eq('A'),'rv']=np.exp(10)
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-02')]})
 x,b=a.features(p,q,241,U);expected=(2*.25)/(5+.25**2)
 np.testing.assert_allclose(b,[expected]);np.testing.assert_allclose(x,expected*.25)

def test_strict_dates_future_drop_and_cold_start():
 p=panel();q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-23'])})
 for n in (240,241,242):
  x,b=a.features(p,q,n,U);np.testing.assert_array_equal(x[0],np.zeros(3));assert b[0]==0
  z,c=a.features(p.iloc[:66],q,n,U);np.testing.assert_array_equal(x,z);np.testing.assert_array_equal(b,c)

def test_drop_incomplete_dates_and_duplicate_rejected():
 p=panel().drop(index=0)
 table=a.complete(p,U);assert len(table)==23 and table.index.min()==pd.Timestamp('2020-01-02')
 with pytest.raises(ValueError):a.complete(pd.concat([p,p.iloc[:1]]),U)

def test_beta_uses_only_last_sixty_three_dates():
 p=panel(64);changed=p.copy();changed.loc[changed.tp.eq(pd.Timestamp('2020-01-01')),'rv']=np.exp(-2)
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-03-05')]})
 for n in (240,241,242):
  x,b=a.features(p,q,n,U);z,c=a.features(changed,q,n,U)
  # Compensated pandas rolling can retain roundoff from an expired row.
  np.testing.assert_allclose(x,z,rtol=0,atol=1e-15)
  np.testing.assert_allclose(b,c,rtol=0,atol=1e-15)
