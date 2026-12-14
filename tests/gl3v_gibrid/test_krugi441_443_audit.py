"""Independent projection, readiness and past-only tests for K444–446."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit441',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi441_443.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample():
 u=np.zeros(63);u[:2]=[1,-1]
 return np.column_stack([3+u,4+2*u,5-u,np.ones(63),7+2*u]),np.array([3.125,4.25,4.875,1,7.5])

def test_manual_projection_same_historical_loading_on_today():
 H,d=sample();s=np.sqrt(2/63);v=.125/s
 np.testing.assert_allclose(a.projection(H,d,441),[v]*3,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.projection(H,d,442),[v]*3,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.projection(H,d,443),[-v]*3,rtol=1e-12,atol=1e-14)

def test_without_intercept_rms_not_centered_standard_deviation():
 A=np.r_[np.tile([1.,-1.],31),0];H=np.column_stack([np.full(63,2.),np.full(63,3.),np.full(63,4.),A,np.full(63,4.)]);d=np.array([2,3,4,10,4.])
 for n,expected in [(441,1),(442,1),(443,-1)]:np.testing.assert_allclose(a.projection(H,d,n),[expected]*3,rtol=1e-12,atol=1e-14)

def test_zero_market_or_stock_scale_or_individual_factor_scale():
 H,d=sample()
 for n in (441,442,443):
  Z=H.copy();Z[:,3]=0;assert not a.projection(Z,d,n).any()
  Z=H.copy();Z[:,4]=7*Z[:,3];assert not a.projection(Z,d,n).any()
  Z=H.copy();Z[:,0]=3*Z[:,3];assert a.projection(Z,d,n)[0]==0

def test_complete51_grid_and_zero_return_days_kept():
 ts=pd.date_range('2018-01-01 10:00',periods=51,freq='10min');f=pd.DataFrame({'ticker':'A','timestamp':ts,'r':np.arange(51)/10000})
 out=a.stock_daily(f);assert len(out)==1;np.testing.assert_allclose(out.Y,[sum(f.r)],rtol=1e-12,atol=1e-14)
 assert a.stock_daily(f.iloc[:-1]).empty
 off=f.copy();off.loc[0,'timestamp']+=pd.Timedelta(minutes=1);assert a.stock_daily(off).empty
 zero=f.copy();zero['r']=0;assert len(a.stock_daily(zero))==1 and a.stock_daily(zero).Y.iloc[0]==0
 with pytest.raises(AssertionError):a.stock_daily(pd.concat([f,f.iloc[:1]]))

def test_63_previous_intersection_and_zero_output_is_ready():
 dates=pd.date_range('2018-01-01',periods=65);f=pd.DataFrame(0.,index=dates,columns=['U','C','B','A']);s=pd.DataFrame({'ticker':'A','date':dates,'Y':0.})
 assert a.daily(s.iloc[:63],f,441).empty
 ready=a.daily(s.iloc[:64],f,441);assert len(ready)==1 and ready.date.iloc[0]==dates[63] and not ready[['x1','x2','x3']].to_numpy().any()
 assert a.daily(s,f.drop(dates[0]),441).date.iloc[0]==dates[64]


def test_clipping_precedes_full_h_mean_and_staleness():
 H,d=sample();d[:3]*=1e6;np.testing.assert_array_equal(a.projection(H,d,441),[3,3,3])
 dates=pd.to_datetime(['2018-01-01','2018-01-02']);hist=pd.DataFrame({'ticker':'A','date':dates,'x1':[3.,0],'x2':[3.,0],'x3':[3.,0]})
 q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2018-01-02','2018-01-03','2018-01-09','2018-01-10'])})
 x,d=a.source.old.features(q,hist,2);np.testing.assert_allclose(x,[[0]*3,[1.5]*3,[1.5]*3,[0]*3],rtol=1e-12,atol=1e-14);assert d[0]==dates[0].to_datetime64() and d[-1]==dates[-1].to_datetime64()

def test_future_inputs_do_not_change_fixed_query():
 rng=np.random.default_rng(42);dates=pd.date_range('2018-01-01',periods=100);f=pd.DataFrame(rng.normal(size=(100,4)),index=dates,columns=['U','C','B','A']);s=pd.DataFrame({'ticker':'A','date':dates,'Y':rng.normal(size=100)});q=pd.DataFrame({'ticker':['A'],'date':[dates[90]]})
 ff=f.copy();ff.loc[ff.index>=dates[90]]*=100;ss=s.copy();ss.loc[ss.date>=dates[90],'Y']+=100
 for n in (441,442,443):
  x,d=a.source.old.features(q,a.daily(s,f,n),5);y,e=a.source.old.features(q,a.daily(ss,ff,n),5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,441)

def test_108_daily_clock_minimum_and_first_five_denominator():
 dates=pd.date_range('2018-01-01 10:00',periods=10,freq='10min')
 p=pd.DataFrame({'begin':dates,'end':dates+pd.Timedelta(minutes=9),'close':np.arange(1.,11.)})
 extra=pd.DataFrame({'begin':pd.to_datetime(['2018-01-01 09:50','2018-01-01 18:20','2018-01-01 18:25']), 'end':pd.to_datetime(['2018-01-01 09:59','2018-01-01 18:30','2018-01-02 00:01']), 'close':[100.,200.,300.]})
 d=a.external.daily_statistics(pd.concat([p,extra],ignore_index=True));assert len(d)==1 and d.r.iloc[0]==10 and d.e.iloc[0]==3
 assert a.external.daily_statistics(p.iloc[:-1]).empty
 signal=np.log(d.r.iloc[0]/d.e.iloc[0]);assert signal>0;np.testing.assert_array_equal(np.array([1,1,-1,-1])*signal,[signal,signal,-signal,-signal])
