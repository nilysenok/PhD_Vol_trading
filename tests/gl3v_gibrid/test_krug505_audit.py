from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('a505',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug505.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def candle_fixture():
 H=np.r_[1.,2.,np.zeros(22)];r=np.r_[0.,2.,np.zeros(22)];U=np.r_[8.,2.,np.zeros(22)];close=np.exp(r/2)
 return pd.DataFrame(dict(timestamp=pd.date_range('2019-01-01 10:00',periods=24,freq='10min'),open=np.exp(-r/2),close=close,high=np.exp(H/2),low=np.exp(-H/2),volume=U/close))

def test_manual_mechanisms_and_true_ten_minute_neighbor():
 raw=candle_fixture();q=a.daily(raw,'A');np.testing.assert_allclose(q[['x1','x2','x3']].iloc[0],[.2,.6,.8],rtol=0,atol=1e-14)
 raw.loc[1:,'timestamp']+=pd.Timedelta(minutes=10);q=a.daily(raw,'A');np.testing.assert_allclose(q[['x1','x2','x3']].iloc[0],[.2,.6,0.],rtol=0,atol=1e-14)

def test_day_eligibility_flat_bars_and_invariance_to_nominal():
 raw=candle_fixture();assert a.daily(raw.iloc[:23],'A').empty
 zero=raw.copy();zero['volume']=0.;assert a.daily(zero,'A').empty
 zero=raw.copy();zero[['open','close','high','low']]=1.;assert a.daily(zero,'A').empty
 ref=a.daily(raw,'A')[['x1','x2','x3']];scaled=raw.copy();scaled[['open','close','high','low']]*=7;scaled.volume*=100
 np.testing.assert_allclose(a.daily(scaled,'A')[['x1','x2','x3']],ref,rtol=0,atol=1e-14)
 bad=raw.copy();bad.loc[0,'volume']=-1
 with pytest.raises(AssertionError):a.daily(bad,'A')

def test_twenty_two_past_usable_days_median_and_positive_part():
 dates=pd.date_range('2019-01-01',periods=24);p=pd.DataFrame(dict(ticker='A',date=dates,x1=np.r_[np.ones(22),3.,0.],x2=np.r_[np.ones(22),0.,3.],x3=np.ones(24)))
 q=a.centered(p);np.testing.assert_array_equal(q[['x1','x2','x3']].iloc[:22],0.);np.testing.assert_array_equal(q[['x1','x2','x3']].iloc[22],[2.,0.,0.]);np.testing.assert_array_equal(q[['x1','x2','x3']].iloc[23],[0.,2.,0.])
 # The current day cannot change its own median reference.
 changed=p.copy();changed.loc[22,'x1']=100.;assert a.centered(changed).iloc[22].x1==99.

def test_strict_last_private_day_warmup_and_no_staleness_rule():
 p=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2019-01-01','2019-01-10']),x1=[0.,.3],x2=[0.,.2],x3=[0.,.1]))
 q=pd.DataFrame(dict(ticker=['A','A','A','B'],date=pd.to_datetime(['2019-01-01','2019-01-10','2019-02-01','2019-02-01'])))
 x,d=a.features(q,p);np.testing.assert_array_equal(x[0],0.);assert pd.isna(d[0]);np.testing.assert_array_equal(x[1],0.);assert d[1]==np.datetime64('2019-01-01');np.testing.assert_array_equal(x[2],[.3,.2,.1]);assert d[2]==np.datetime64('2019-01-10');assert pd.isna(d[3])

def frame():
 p=pd.DataFrame(dict(ticker=['A','B','A','B'],date=pd.to_datetime(['2019-01-02','2019-01-02','2019-01-03','2019-01-04']),tp=pd.to_datetime(['2019-01-02','2019-01-02','2019-01-03','2019-01-03']),rv=[2.,4.,8.,16.]));p[a.BASE]=1.;return p

def test_hierarchy_against_direct_sums_and_zero_other_coefficients():
 p=frame();x=np.full((4,3),.25)
 for j in range(3):
  b=a.regression(p,x,j);expected=[]
  for i,q in p.iterrows():
   mature=p.tp<q.date;g=np.sum(x[mature,j]*(p.rv[mature]-1))/(17+np.sum(x[mature,j]**2));local=mature&p.ticker.eq(q.ticker);u=(np.sum(x[local,j]*(p.rv[local]-1))+17*g)/(17+np.sum(x[local,j]**2));expected.append(np.clip(u,-.5,0) if j==0 else max(0,u))
  np.testing.assert_allclose(b[:,j],expected,rtol=0,atol=1e-15);np.testing.assert_array_equal(np.delete(b,j,axis=1),0.)
  assert (b[:2]==0).all()

def test_future_targets_and_bars_do_not_change_past():
 p=frame();x=np.full((4,3),.25);before=a.regression(p,x,1);p.loc[p.tp.ge(pd.Timestamp('2019-01-03')),'rv']=1e10;np.testing.assert_array_equal(before[:3],a.regression(p,x,1)[:3])
 history=pd.DataFrame(dict(ticker='A',date=pd.date_range('2019-01-01',periods=30),x1=np.linspace(0,1,30),x2=np.linspace(1,0,30),x3=.5));q=pd.DataFrame(dict(ticker=['A'],date=[pd.Timestamp('2019-01-26')]))
 ref=a.features(q,a.centered(history));history.loc[history.date.ge(q.date.iloc[0]),['x1','x2','x3']]=1000.;other=a.features(q,a.centered(history));np.testing.assert_array_equal(ref[0],other[0]);np.testing.assert_array_equal(ref[1],other[1])

def test_directional_bound_and_unbounded_upward_response():
 p=frame();p['rv']=1e6;x=np.ones((4,3));b=a.regression(p,x,0);assert (b==0).all();p['rv']=0.;b=a.regression(p,x,0);assert (b[:,0]>=-.5).all();F,B=a.prediction(p,x,b);assert (F>=.5).all()
 p['rv']=1e6;b=a.regression(p,x,1);assert b[:,1].max()>2;F,B=a.prediction(p,x,b);assert F.max()>2;np.testing.assert_array_equal(B,np.log(F/p[a.BASE]))
 x[:]=0;F,B=a.prediction(p,x,b);np.testing.assert_array_equal(F,p[a.BASE]);np.testing.assert_array_equal(B,0.)

def test_gate_is_required_before_real_read():
 assert not a.APPROVED
 with pytest.raises(AssertionError):a.gate()

def test_future_raw_candles_through_whole_feature_pipeline():
 days=pd.date_range('2019-01-01',periods=35);blocks=[]
 for i,d in enumerate(days):
  p=candle_fixture();p.timestamp=p.timestamp+(d-days[0]);p.loc[0,'volume']*=1+i*i/100.;blocks.append(p)
 raw=pd.concat(blocks,ignore_index=True);query=pd.DataFrame(dict(ticker=['A'],date=[days[28]]));baseline=a.features(query,a.centered(a.daily(raw,'A')))
 changed=raw.copy();future=changed.timestamp.dt.normalize().ge(days[28]);changed.loc[future,'open']=1.;changed.loc[future,'high']=4.;changed.loc[future,'low']=.25;changed.loc[future,'close']=2.;changed.loc[future,'volume']*=10000
 altered=a.features(query,a.centered(a.daily(changed,'A')));np.testing.assert_array_equal(baseline[0],altered[0]);np.testing.assert_array_equal(baseline[1],altered[1]);assert baseline[0].sum()>0
