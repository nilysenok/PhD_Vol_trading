"""Complete causal histories, disjoint power ages and clipping order."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit333',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi333_335.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=('A','B')

def source(count=300):
 return pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2014-01-01')+pd.Timedelta(days=i),rv=float(i+1)*(1 if t=='A' else 2),jump=float(i+1)*(.2 if t=='A' else .5)) for i in range(count) for t in U])

def test_full_dates_jump_boundaries_and_warmup():
 p=source();table=a.transform(p,333,U)
 assert len(table)==300-22-252 and table.index.min()==pd.Timestamp('2014-01-01')+pd.Timedelta(days=274)
 bad=p.copy();bad.loc[0,'jump']=-1.
 assert len(a.transform(bad,333,U))==len(table)-1
 bad=p.copy();bad.loc[0,'jump']=bad.loc[0,'rv']+1
 assert len(a.transform(bad,333,U))==len(table)-1
 with pytest.raises(AssertionError):a.transform(pd.concat([p,p.iloc[:1]]),333,U)

def test_previous_medians_not_current_and_no_future_fill():
 p=source();table=a.transform(p,333,U)
 first=274;rv=np.arange(1.,301.);V=np.array([np.median(rv[i-22:i]) for i in range(22,len(rv))]);y=np.log1p(.8*rv[22:]/V)
 np.testing.assert_allclose(table.iloc[0,0],y[252]-np.median(y[:252]),atol=1e-15)
 changed=p.copy();changed.loc[changed.date.gt(table.index[0]),'rv']*=1000;changed.loc[changed.date.gt(table.index[0]),'jump']=0.
 np.testing.assert_array_equal(a.transform(changed,333,U).loc[:table.index[0]],table.loc[:table.index[0]])

def test_synthetic_all_three_formulas_and_market_median():
 p=source()
 for n in (333,334,335):assert np.isfinite(a.transform(p,n,U)).all().all()
 # Constant proportional scales imply identical log(rv/V), centered cross-section zero.
 np.testing.assert_allclose(a.transform(p,335,U),0.,atol=1e-15)

def test_age_order_disjoint_bands_and_horizon_weights():
 dates=pd.date_range('2020-01-01',periods=252)
 table=pd.DataFrame({'A':np.arange(1.,253.)/252},index=dates)
 q=pd.DataFrame({'ticker':['A'],'date':[dates[-1]+pd.Timedelta(days=1)]})
 x,observed=a.features(q,table,22)
 for j,(left,right) in enumerate(((1,5),(6,22),(23,252))):
  age=np.arange(left,right+1);w=(age+22.)**(-.5);v=(253-age)/252
  np.testing.assert_allclose(x[0,j],np.sum(w*v)/w.sum(),atol=1e-15)
 assert observed[0]==dates[-1].to_datetime64()

def test_partial_band_zero_source_date_and_strict_current_date():
 table=pd.DataFrame({'A':np.ones(22)},index=pd.date_range('2020-01-01',periods=22))
 q=pd.DataFrame({'ticker':['A','A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-06','2020-01-23'])})
 x,date=a.features(q,table,1);np.testing.assert_array_equal(x,[[0,0,0],[1,0,0],[1,1,0]])
 assert np.isnat(date[0]) and date[1]<q.date.iloc[1].to_datetime64()
 np.testing.assert_array_equal(a.features(q.iloc[:2],table,1)[0],a.features(q.iloc[:2],table.iloc[:5],1)[0])

def test_clip_final_mean_not_individual_observations():
 table=pd.DataFrame({'A':[100.,-1.,-1.,-1.,-1.]},index=pd.date_range('2020-01-01',periods=5))
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-06')]})
 x,_=a.features(q,table,1);assert x[0,0]==2 and x[0,1]==0 and x[0,2]==0
