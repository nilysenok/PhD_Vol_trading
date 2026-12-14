"""Independent K507 common-clock, signed diffusion and strict-maturity tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit504',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug504.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def pulse(n,own,others):
 r=np.zeros((n,17));r[own,0]=1;r[others,1:]=1;return r

def test_manual_excludes_own_and_adjacent_delay_direction():
 x=a.day_features(pulse(24,0,23));np.testing.assert_allclose(x[0],[1,1,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.day_features(pulse(24,10,9))[0],[0,0,1],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.day_features(pulse(24,9,10))[0],[0,0,0],rtol=1e-12,atol=1e-14)


def test_floor_half_last_six_and_scale_sign_invariance():
 np.testing.assert_allclose(a.day_features(pulse(25,11,12))[0,0],1,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(a.day_features(pulse(25,12,11))[0,0],0,rtol=1e-12,atol=1e-14)
 r=np.random.default_rng(42).normal(size=(37,17));expected=a.day_features(r);scale=np.linspace(.25,4,17);scale[::2]*=-1;np.testing.assert_allclose(a.day_features(r*scale),expected,rtol=1e-12,atol=1e-14);assert ((expected>=0)&(expected<=1+1e-14)).all()
 zero=r.copy();zero[:,0]=0;assert a.day_features(zero) is None


def frame(matrix,date='2000-01-01'):
 times=pd.date_range(pd.Timestamp(date)+pd.Timedelta(hours=10),periods=len(matrix),freq='10min');return pd.DataFrame([(ticker,t,value) for j,ticker in enumerate(a.old.bars.TICKERS) for t,value in zip(times,matrix[:,j])],columns=['ticker','timestamp','r'])


def test_only_shared17_timestamps_atleast24_and_positive_all_energies():
 r=pulse(24,0,23);p=frame(r);assert len(a.daily(p))==17
 missing=p.drop(index=0);assert a.daily(missing).empty
 extra=pd.DataFrame({'ticker':[a.old.bars.TICKERS[0]],'timestamp':[pd.Timestamp('2000-01-01 14:00')],'r':[100.]});pd.testing.assert_frame_equal(a.daily(pd.concat([p,extra],ignore_index=True)),a.daily(p),check_exact=True)
 zero=p.copy();zero.loc[zero.ticker.eq(a.old.bars.TICKERS[0]),'r']=0;assert a.daily(zero).empty
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]],ignore_index=True))


def test_strict_asof_and_no_undocumented_seven_day_expiry():
 days=a.daily(frame(pulse(24,0,23)));ticker=a.old.bars.TICKERS[0];query=pd.DataFrame({'ticker':[ticker]*3,'date':pd.to_datetime(['2000-01-01','2000-01-02','2000-02-01'])});x,d=a.features(query,days)
 np.testing.assert_array_equal(x[0],0.);assert np.isnat(d[0]);np.testing.assert_array_equal(x[1],x[2]);np.testing.assert_allclose(x[1],[1,1,0],rtol=1e-12,atol=1e-14);assert d[2]==np.datetime64('2000-01-01')


def sample():
 p=pd.DataFrame({'ticker':['A']*6+['B']*6,'date':list(pd.date_range('2000-01-01',periods=6))*2});p['tp']=p.date+pd.Timedelta(days=1);p[a.BASE]=np.linspace(1.,2.,len(p));p['rv']=p[a.BASE]*np.r_[.01,.01,100.,100.,100.,100.,.01,.01,100.,100.,100.,100.];X=np.tile([1.,.8,.4],(len(p),1));return p,X


def test_direct_hierarchical17_unclipped_labels_and_only_active_coefficient():
 p,X=sample();y=(p.rv/p[a.BASE]-1).to_numpy()
 for j in range(3):
  F,B,beta=a.slopes(p,X,j)
  for i,row in p.iterrows():
   mature=p.tp<row.date;own=mature&p.ticker.eq(row.ticker);x=X[:,j];g=np.sum(x[mature]*y[mature])/(17+np.sum(x[mature]**2));u=(np.sum(x[own]*y[own])+17*g)/(17+np.sum(x[own]**2));expected=np.clip(u,-.5,0) if j==0 else max(0,u)
   np.testing.assert_allclose(beta[i,j],expected,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(np.delete(beta[i],j),0.)
  np.testing.assert_allclose(F,p[a.BASE]*(1+beta[:,j]*X[:,j]),rtol=1e-12,atol=1e-14);np.testing.assert_allclose(B,np.log(F/p[a.BASE]),rtol=1e-12,atol=1e-14)
  if j==0:assert (F>=.5*p[a.BASE]).all() and (F<=p[a.BASE]).all()
  else:assert (F>=p[a.BASE]).all() and (F>2*p[a.BASE]).any()


def test_absent_signal_preserves_F0_exactly():
 p,X=sample()
 for j in range(3):
  F,B,beta=a.slopes(p,np.zeros_like(X),j);np.testing.assert_array_equal(F,p[a.BASE]);np.testing.assert_array_equal(B,0.);np.testing.assert_array_equal(beta,0.)


def test_fixed_queries_future_bars_and_outcomes_do_not_change_past():
 p=frame(pulse(24,0,23));future=frame(pulse(24,10,9),'2000-01-02');query=pd.DataFrame({'ticker':[a.old.bars.TICKERS[0]],'date':[pd.Timestamp('2000-01-02')]});x,d=a.features(query,a.daily(pd.concat([p,future],ignore_index=True)));y,e=a.features(query,a.daily(p));np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)
 labels,X=sample();cut=pd.Timestamp('2000-01-04');changed=labels.copy();changed.loc[changed.tp>=cut,'rv']=1e10;mask=labels.date<=cut
 for j in range(3):
  for left,right in zip(a.slopes(labels,X,j),a.slopes(changed,X,j)):np.testing.assert_array_equal(np.asarray(left)[mask],np.asarray(right)[mask])


def test_explicit_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='explicit parent admission'):a.audit()
