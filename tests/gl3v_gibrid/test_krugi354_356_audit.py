from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit354',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi354_356.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def bars(days=70):
 dates=pd.bdate_range('2020-01-01',periods=days);blocks=[]
 for i,d in enumerate(dates):
  r2=np.full(51,.0001);cash=np.ones(51)
  if i>=63:r2[11+(i-63)%4]*=5;cash[10+(i-63)%4]*=5
  close=np.exp(np.sqrt(r2));blocks.append(pd.DataFrame({'timestamp':pd.date_range(d+pd.Timedelta(hours=10),periods=51,freq='10min'),
                  'open':1.,'close':close,'volume':cash/close}))
 return pd.concat(blocks,ignore_index=True),dates


def test_previous63_and_exact_lag_direction_and_turnover_scale():
 p,dates=bars();result=a.daily(p)
 assert result.iloc[:63].isna().all().all()
 assert result.loc[dates[63],355]>.99 and result.loc[dates[63],354]<0 and result.loc[dates[63],356]<0
 scaled=p.copy();scaled['volume']*=1e8
 np.testing.assert_allclose(result,a.daily(scaled),rtol=1e-12,atol=1e-14,equal_nan=True)


def test_incomplete_duplicate_negative_nonfinite_or_zero_turnover_day_excluded():
 p,dates=bars();day=p.timestamp.dt.normalize().eq(dates[63]);index=np.flatnonzero(day)[0]
 variants=[p.drop(index),pd.concat([p,p.loc[[index]]],ignore_index=True)]
 for value in (-1.,np.inf,np.nan):
  changed=p.copy();changed.loc[index,'volume']=value;variants.append(changed)
 changed=p.copy();changed.loc[day,'volume']=0;variants.append(changed)
 for frame in variants:assert dates[63] not in a.daily(frame).index


def test_market_min12_h_window_staleness_and_future_raw_bars():
 p,dates=bars(days=75);changed=p.copy();future=p.timestamp.dt.normalize().ge(dates[68])
 changed.loc[future,'volume']*=np.arange(future.sum())%10+1
 def make(frame):
  daily=a.daily(frame).reset_index()
  return a.market_history(pd.concat([daily.assign(ticker=str(j)) for j in range(12)],ignore_index=True))
 old=make(p);other=make(changed)
 query=pd.DataFrame({'ticker':['0','0','0'],'date':[dates[64],dates[68],dates[-1]+pd.Timedelta(days=8)]})
 for n in (354,355,356):
  x,source=a.features(query,5,n,old);xx,_=a.features(query,5,n,other)
  assert source[0]==dates[63] and source[-1]==dates[-1]
  np.testing.assert_array_equal(x[[0,2]],np.zeros((2,3)));assert np.any(x[1]!=0)
  np.testing.assert_array_equal(x[:2],xx[:2])
 daily=a.daily(p).reset_index();insufficient=pd.concat([daily.assign(ticker=str(j)) for j in range(11)],ignore_index=True)
 assert all(frame.empty for frame in a.market_history(insufficient).values())


def test_gate_and_strict_slope_future_target_boundary():
 a.APPROVED=False
 with pytest.raises(AssertionError,match='admission'):a.history('full')
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0;np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
