"""Independent peak bounds, six-bar exclusion and leave-own-out response."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit363',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi363_365.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def frame(r,sq=None):return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=51,freq='10min'),'r':r,'range':np.ones(51) if sq is None else sq})
def test_bounds_first_tie_and_exclusion_of_peak():
 r=np.zeros(51);r[0]=100;r[6]=-2;r[44]=2;r[50]=100
 sq=np.ones(51);sq[7:13]=3;sq[6]=10000
 p=a.sessions(frame(r,sq));assert p.position.iloc[0]==6 and p.move.iloc[0]==-2
 assert p.D6.iloc[0]==.5
 np.testing.assert_allclose(p.W.iloc[0],2/np.sqrt(20008))
 r[6]=0;r[44]=-3;assert a.sessions(frame(r)).position.iloc[0]==44

def test_zero_denominator_and_sign_regimes():
 r=np.zeros(51);r[20]=-2;p=a.sessions(frame(r,np.zeros(51)));assert p.D20.iloc[0]==0
 p=a.sessions(frame(r,np.arange(51.)))
 assert a.reactions({'A':p},364)['A'].iloc[0]==0
 assert a.reactions({'A':p},363)['A'].iloc[0]>0
 p.move=-p.move
 assert a.reactions({'A':p},363)['A'].iloc[0]==0
 assert a.reactions({'A':p},364)['A'].iloc[0]>0

def test_full_grid_and_nonzero_returns():
 p=frame(np.ones(51));assert a.sessions(p.iloc[:-1]).empty
 q=p.copy();q.loc[1,'timestamp']+=pd.Timedelta(minutes=1);assert a.sessions(q).empty
 p.r=0;assert a.sessions(p).empty
 with pytest.raises(AssertionError):a.sessions(pd.concat([p,p.iloc[:1]]))

def test_peers_same_target_position_and_exclude_self_minimum12():
 idx=pd.DatetimeIndex(['2020-01-01']);frames={}
 for j in range(13):
  p=pd.DataFrame({'position':[6 if j==0 else 44],'move':[1.],'W':[1.]},index=idx)
  for i in range(6,45):p[f'D{i}']=-1.
  p['D6']=100. if j==0 else float(j>6);frames[str(j)]=p
 q=a.reactions(frames,365);assert q['0'].iloc[0]==.5
 frames.pop('12');assert all(v.empty for v in a.reactions(frames,365).values())

def test_mean_centering_and_future_bar_mutation():
 rng=np.random.default_rng(42);parts=[]
 for j in range(140):
  p=frame(rng.normal(size=51),rng.uniform(.1,2,size=51));p.timestamp+=pd.Timedelta(days=j);parts.append(p)
 raw=pd.concat(parts,ignore_index=True);sessions=a.sessions(raw)
 y=a.reactions({'A':sessions},363)['A'];assert len(y)==140
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-05-10')]})
 first={str(i):y+i/100 for i in range(12)};first['A']=first.pop('0')
 centered=a.deviations(first)
 expected=y.iloc[63]-y.iloc[:63].mean()
 np.testing.assert_allclose(centered.loc[centered.ticker.eq('A')].deviation.iloc[0],expected)
 x,obs=a.features(q,centered,1)
 raw.loc[raw.timestamp.ge(q.date.iloc[0])&raw.timestamp.dt.hour.ge(15),'range']*=1000
 changed=a.reactions({'A':a.sessions(raw)},363)['A'];assert not np.array_equal(changed,y)
 after={str(i):changed+i/100 for i in range(12)};after['A']=after.pop('0')
 xx,date=a.features(q,a.deviations(after),1);np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(obs,date)

def test_strict_source_date_and_stale_boundary():
 data=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-01')],'common':[1.],'idio':[2.],'product':[2.]})
 q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-08','2020-01-09'])})
 x,date=a.features(q,data,1);np.testing.assert_array_equal(x,[[0,0,0],[1,2,2],[1,2,2],[0,0,0]])
 assert np.isnat(date[0]) and date[-1]==data.date.iloc[0].to_datetime64()
def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Real audit waits'):a.forecasts('full',1,363)
