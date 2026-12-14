"""Independent reliability moments, causal warmup and disjoint age bands."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit351',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi351_353.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def frame(r):return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=51,freq='10min'),'r':r,'range':np.ones(51)})
def test_full_grid_and_nonzero():
 p=frame(np.ones(51));assert len(a.daily(p,351))==1
 assert a.daily(p.iloc[:-1],351).empty
 q=p.copy();q.loc[1,'timestamp']+=pd.Timedelta(minutes=1);assert a.daily(q,351).empty
 p.r=0;assert a.daily(p,351).empty
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]]),351)
def test_concentration_and_adjacent_pairs():
 np.testing.assert_allclose(a.daily(frame(np.ones(51)),351).q,1/np.sqrt(51))
 np.testing.assert_allclose(a.daily(frame(np.ones(51)),352).q,100/51)
 assert a.daily(frame((-1.)**np.arange(51)),352).q.iloc[0]==0
 r=np.zeros(51);r[20]=1
 assert a.daily(frame(r),351).q.iloc[0]==1 and a.daily(frame(r),352).q.iloc[0]==1
 r=np.arange(1.,52.);np.testing.assert_allclose(a.daily(frame(r),352).q,np.sum((r[:-1]+r[1:])**2)/(2*np.sum(r*r)))
def test_range_units():
 p=frame(np.ones(51));np.testing.assert_allclose(a.daily(p,353).q,np.log(2))
 raw=pd.DataFrame({'timestamp':p.timestamp,'open':100.,'close':101.,'high':102.,'low':99.})
 first=a.bars.clean(raw,'A');raw[['open','close','high','low']]*=5000
 second=a.bars.clean(raw,'A')
 np.testing.assert_allclose(a.daily(first,353),a.daily(second,353),rtol=1e-12,atol=1e-14)
def test_warmup_and_no_final_product_clip():
 dates=pd.date_range('2020-01-01',periods=65)
 d=pd.DataFrame({'s':np.arange(1.,66.),'q':np.arange(65.)},index=dates)
 m=a.memory(d);assert m.index[0]==dates[63]
 np.testing.assert_allclose(m.iloc[0],2*np.log(2))
 d.loc[dates[-1],"s"]=1e10;assert a.memory(d).iloc[-1]==4

def test_disjoint_bands_strictness_and_freshness():
 dates=pd.date_range('2020-01-01',periods=22);data={'A':pd.Series(np.arange(1.,23.),index=dates)}
 q=pd.DataFrame({'ticker':['A']*4,'date':[dates[0],dates[-1]+pd.Timedelta(days=1),dates[-1]+pd.Timedelta(days=7),dates[-1]+pd.Timedelta(days=8)]})
 x,obs=a.features(q,data,1);np.testing.assert_array_equal(x,[[0,0,0],[22,19.5,9],[22,19.5,9],[0,0,0]])
 assert np.isnat(obs[0]) and obs[-1]==dates[-1].to_datetime64()

def test_future_profile_mutation():
 parts=[]
 for j,day in enumerate(pd.date_range('2020-01-01',periods=100)):
  p=frame(np.linspace(.1,2.,51)*(1+j*np.arange(51)/5000));p.timestamp+=pd.Timedelta(days=j);parts.append(p)
 raw=pd.concat(parts,ignore_index=True);query=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-04-01')]})
 before=a.memory(a.daily(raw,351));x,obs=a.features(query,{'A':before},1)
 raw.loc[raw.timestamp.ge(query.date.iloc[0])&raw.timestamp.dt.hour.ge(15),'r']*=1000
 after=a.memory(a.daily(raw,351));assert not np.array_equal(before.to_numpy(),after.to_numpy())
 y,date=a.features(query,{'A':after},1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(obs,date)
def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Real audit waits'):a.forecasts('full',1,351)
