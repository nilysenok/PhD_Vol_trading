"""Independent K514 synthetic tests, before actual panels."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit511',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug511.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_positive_only_and_zero_market_norm():
 r=np.ones((24,17))*np.arange(1.,18.);q=a.shares(r)
 np.testing.assert_allclose(q[:,0],1.,rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(q[:,1],0.);np.testing.assert_allclose(q[:,2],1.,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(q[:,3],0.,rtol=0,atol=1e-14)
 u=np.r_[np.ones(12),-np.ones(12)];r=np.repeat(u[:,None],17,axis=1);r[:,9:]*=-1
 np.testing.assert_array_equal(a.shares(r)[0],0.)
 r[:,0]=0;assert a.shares(r) is None


def test_exact_kink_and_negative_loading_not_own_negative_returns():
 u=np.r_[-np.ones(12),np.ones(12)];r=np.repeat(u[:,None],17,axis=1);r[:,0]=np.abs(u)
 q=a.shares(r)[0]
 np.testing.assert_allclose(q,[0.,.5,.5,1.],rtol=1e-12,atol=1e-14)
 r[:,0]=-u;q=a.shares(r)[0]
 np.testing.assert_allclose(q,[1.,.5,.5,0.],rtol=1e-12,atol=1e-14)


def test_convex_shares_sign_swap_scale_permutation():
 r=np.random.default_rng(42).normal(size=(37,17));q=a.shares(r)
 assert ((q>=0)&(q<=1)).all() and (q[:,3]<=1-q[:,0]).all()
 np.testing.assert_allclose(q[:,3],np.clip(q[:,1]+q[:,2]-q[:,0],0,1-q[:,0]),rtol=0,atol=0)
 reverse=a.shares(-r)
 np.testing.assert_allclose(reverse,q[:,[0,2,1,3]],rtol=1e-12,atol=1e-14)
 order=np.random.default_rng(4).permutation(17)
 np.testing.assert_allclose(a.shares(3*r[:,order]),q[order],rtol=1e-12,atol=1e-14)


def frame(matrix):
 return pd.DataFrame([(ticker,t,value) for j,ticker in enumerate(a.bars.bars.TICKERS) for t,value in zip(pd.date_range('2000-01-01 10:00',periods=len(matrix),freq='10min'),matrix[:,j])],columns=['ticker','timestamp','r'])


def test_common_grid_and_individual_rv_admission():
 p=frame(np.ones((24,17)));q=a.daily(p);assert len(q)==17
 assert a.daily(p.drop(index=0)).empty
 rv=q[['ticker','date']].assign(rv=0.);rv.loc[0,'rv']=1.
 z=a.decompose(q,rv);assert len(z)==1
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]],ignore_index=True))


def test_weighted_and_uniform_components_exact_formulas():
 rv=np.arange(1.,253.);s=np.full(252,.2);minus=np.full(252,.3);k=np.full(252,.4)
 for h in (1,5,22):
  w=a.previous.weights(h);z=w*w/np.sum(w*w)
  expected=[np.dot(z,rv*.3)+np.dot(w,rv*.7),np.dot(z,rv*.4)+np.dot(w,rv*.6),np.dot(z,rv*.2)+np.mean(rv*.4)+np.dot(w,rv*.4)]
  np.testing.assert_allclose(a.estimate(rv,s,minus,k,h),expected,rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(a.estimate(np.ones(252),s,minus,k,h),1.,rtol=1e-12,atol=1e-14)


def test_strict_history_fixed_queries_and_cold_fallback():
 dates=pd.date_range('2014-01-01',periods=270,freq='B');p=pd.DataFrame(dict(ticker='A',date=dates,rv=np.arange(1.,271.),s=.2,minus=.3,kappa=.4));q=pd.DataFrame(dict(ticker=['A']*3,date=[dates[251],dates[252],dates[260]]));U=np.array([5.,6.,7.]);cut=dates[260]
 for h in (1,5,22):
  X,ready,observed=a.levels(p,q,U,h);assert not ready[0] and np.isnat(observed[0]);np.testing.assert_array_equal(X[0],[5.]*3)
  v=p[['rv','s','minus','kappa']].iloc[:252].to_numpy()[::-1]
  np.testing.assert_array_equal(X[1],a.estimate(*v.T,h))
  changed=p.copy();changed.loc[changed.date>=cut,['rv','s','minus','kappa']]=[1e8,0.,1.,0.]
  for history in (changed,p.loc[p.date<cut]):
   z,r,d=a.levels(history,q,U,h);np.testing.assert_array_equal(X,z);np.testing.assert_array_equal(ready,r);np.testing.assert_array_equal(observed,d)


def test_future_bars_cannot_change_past_shares():
 first=frame(np.random.default_rng(2).normal(size=(24,17)));future=frame(np.ones((24,17)));future['timestamp']+=pd.Timedelta(days=1)
 q=a.daily(pd.concat([first,future],ignore_index=True));pd.testing.assert_frame_equal(q.loc[q.date.eq('2000-01-01')].reset_index(drop=True),a.daily(first),check_exact=True)


def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='explicit root permission'):a.audit()
