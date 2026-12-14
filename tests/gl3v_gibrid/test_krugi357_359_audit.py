"""Independent joint cosines, both causal centering stages and lag reversal."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit357',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi357_359.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def raw(days=140):
 rng=np.random.default_rng(42);parts=[]
 for j,day in enumerate(pd.date_range('2020-01-01',periods=days)):
  parts.append(pd.DataFrame({'timestamp':pd.date_range(day+pd.Timedelta(hours=10),periods=51,freq='10min'),'r':rng.normal(size=51),'turnover':rng.uniform(.1,10,size=51)}))
 return pd.concat(parts,ignore_index=True)
def test_full_grid_and_nonnegative_volume_and_joint_norm():
 p=raw(64);assert len(a.cosines(p))==1
 assert a.cosines(p.iloc[:-1]).empty
 p.loc[len(p)-1,'turnover']=-1;assert a.cosines(p).empty
 p=raw(64);p.r=0;assert a.cosines(p).empty
 p=raw(64);p.turnover=0;assert a.cosines(p).empty
 p=raw(64)
 with pytest.raises(AssertionError):a.cosines(pd.concat([p,p.iloc[:1]]))
def test_cosine_positions_against_explicit_sixty_three_day_means():
 p=raw(64);rr=p.r.to_numpy().reshape(64,51);tt=p.turnover.to_numpy().reshape(64,51)
 pp=rr*rr;pp/=pp.sum(axis=1)[:,None];tt/=tt.sum(axis=1)[:,None]
 P=pp[-1]-pp[:-1].mean(axis=0);V=tt[-1]-tt[:-1].mean(axis=0)
 cos=lambda x,y:np.dot(x,y)/np.sqrt(np.dot(x,x)*np.dot(y,y))
 expected=[cos(P,V),cos(P[1:],V[:-1]),cos(P[:-1],V[1:])]
 np.testing.assert_allclose(a.cosines(p).iloc[0],expected,rtol=1e-12,atol=1e-14)
def test_units_and_time_reversal():
 p=raw();q=p.copy();q.turnover*=5000;q.r*=100
 np.testing.assert_allclose(a.cosines(p),a.cosines(q),rtol=1e-12,atol=1e-14)
 q=p.copy();q[['r','turnover']]=q.groupby(q.timestamp.dt.normalize())[['r','turnover']].transform(lambda v:v.iloc[::-1].to_numpy())
 first=a.cosines(p);reverse=a.cosines(q)
 np.testing.assert_allclose(first.A,reverse.A,atol=1e-14)
 np.testing.assert_allclose(first.B,reverse.C,atol=1e-14)
 np.testing.assert_allclose(a.daily(p,357),-a.daily(q,357),atol=1e-14)
 for n in (358,359):np.testing.assert_allclose(a.daily(p,n),a.daily(q,n),atol=1e-14)
def test_constant_shares_no_norm_and_first_centering():
 p=raw();p.r=0;p.turnover=0
 for j in range(140):p.loc[51*j,['r','turnover']]=1
 assert a.cosines(p).empty
 p=raw();c=a.cosines(p);assert c.index.min()==pd.Timestamp('2020-03-04')
 assert np.isfinite(c.to_numpy()).all() and (abs(c.to_numpy())<=1+1e-14).all()
def test_second_centering_prior_mean_and_coverage():
 dates=pd.date_range('2020-01-01',periods=65)
 data={str(i):pd.Series(np.arange(65.)**2,index=dates) for i in range(12)}
 out=a.deviations(data);assert len(out)==24
 expected=63**2-np.mean(np.arange(63.)**2)
 np.testing.assert_allclose(out.loc[out.date.eq(dates[63]),'deviation'],expected)
 data.pop('11');assert a.deviations(data).empty

def test_future_mutation_and_mean_after_filter():
 p=raw();q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-05-10')]})
 first={str(i):a.daily(p,357)+i/100 for i in range(12)};first['A']=first.pop('0')
 x,obs=a.features(q,a.deviations(first),5)
 after=p.copy();after.loc[after.timestamp.ge(q.date.iloc[0])&after.timestamp.dt.hour.ge(15),'turnover']*=1000
 changed={str(i):a.daily(after,357)+i/100 for i in range(12)};changed['A']=changed.pop('0')
 assert not np.array_equal(first['A'].to_numpy(),changed['A'].to_numpy())
 y,date=a.features(q,a.deviations(changed),5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(obs,date)
def test_strict_source_date_and_stale_boundary():
 data=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-01')],'common':[1.],'idio':[2.],'product':[2.]})
 q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-08','2020-01-09'])})
 x,date=a.features(q,data,1);np.testing.assert_array_equal(x,[[0,0,0],[1,2,2],[1,2,2],[0,0,0]])
 assert np.isnat(date[0]) and date[-1]==data.date.iloc[0].to_datetime64()
def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Real audit waits'):a.forecasts('full',1,357)
