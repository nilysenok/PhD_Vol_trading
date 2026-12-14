"""Full-grid rejection, time reversal, current product and causal freshness."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit342',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi342_344.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def frame(r):return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=51,freq='10min'),'r':r})

def test_full_grid_and_nonzero_sum_and_duplicates():
 p=frame(np.ones(51));assert len(a.daily(p,342))==1
 assert a.daily(p.iloc[:-1],342).empty
 q=p.copy();q.loc[1,'timestamp']+=pd.Timedelta(minutes=1);assert a.daily(q,342).empty
 p.r=0.;assert a.daily(p,342).empty
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]]),342)

def test_time_reversal_center_width_and_maximum():
 r=np.linspace(.1,2.,51);p=frame(r);reverse=frame(r[::-1])
 np.testing.assert_allclose(a.daily(p,342).iloc[0]+a.daily(reverse,342).iloc[0],1.,atol=1e-15)
 for n in (343,344):np.testing.assert_allclose(a.daily(p,n),a.daily(reverse,n),atol=1e-15)
 r=np.zeros(51);r[-1]=1;p=frame(r)
 assert a.daily(p,342).iloc[0]==1 and a.daily(p,343).iloc[0]==0 and a.daily(p,344).iloc[0]==1

def test_prior_sixty_three_valid_days_and_market_coverage():
 dates=pd.date_range('2020-01-01',periods=65)
 indicators={str(i):pd.Series(np.arange(65.),index=dates) for i in range(12)}
 p=a.deviations(indicators);assert len(p)==24 and p.date.min()==dates[63]
 np.testing.assert_array_equal(p.deviation,np.full(24,32.))
 indicators.pop('11');assert a.deviations(indicators).empty

def test_product_before_averaging_after_market_filter():
 dates=pd.date_range('2020-01-01',periods=66)
 indicators={str(i):pd.Series([0.]*63+([2.,4.,6.] if i==0 else [1.,2.,3.]),index=dates) for i in range(12)}
 indicators['11'].iloc[-1]=np.nan  # Only 11 deviations: remove this date before h-average.
 data=a.deviations(indicators);q=pd.DataFrame({'ticker':['0'],'date':[dates[-1]+pd.Timedelta(days=1)]})
 x,date=a.features(q,data,2);np.testing.assert_array_equal(x,[[1.5,1.5,2.5]])
 assert date[0]==dates[-2].to_datetime64()
 assert x[0,2]!=x[0,0]*x[0,1]

def test_source_date_even_if_insufficient_or_stale_strict_past():
 data=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-01')],'common':[1.],'idio':[2.],'product':[2.]})
 q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-08','2020-01-09'])})
 x,date=a.features(q,data,1);np.testing.assert_array_equal(x,[[0,0,0],[1,2,2],[1,2,2],[0,0,0]])
 assert np.isnat(date[0]) and date[-1]==data.date.iloc[0].to_datetime64()
 x,date=a.features(q.iloc[1:2],data,5);np.testing.assert_array_equal(x,np.zeros((1,3)));assert not np.isnat(date[0])

def test_future_bars_cannot_change_past_deviations_or_queries():
 dates=pd.date_range('2020-01-01',periods=70)
 raw={}
 for i in range(12):
  parts=[]
  for j,day in enumerate(dates):
   p=frame(np.linspace(.1,2.,51)*(1+j*np.arange(51)/5000)+i/100)
   p.timestamp+=day-pd.Timestamp('2020-01-01');parts.append(p)
  raw[str(i)]=pd.concat(parts,ignore_index=True)
 ind={t:a.daily(p,342) for t,p in raw.items()}
 q=pd.DataFrame({'ticker':['0'],'date':[dates[66]]})
 data=a.deviations(ind);x,observed=a.features(q,data,1)
 changed={t:p.copy() for t,p in raw.items()}
 for p in changed.values():p.loc[p.timestamp.ge(dates[66])&p.timestamp.dt.hour.ge(15),'r']*=1000
 after={t:a.daily(p,342) for t,p in changed.items()}
 assert not np.array_equal(after['0'].to_numpy(),ind['0'].to_numpy())
 z,date=a.features(q,a.deviations(after),1)
 np.testing.assert_array_equal(x,z);np.testing.assert_array_equal(observed,date)

def test_no_real_reads_before_signal():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Real audit waits'):a.forecasts('full',1,342)
