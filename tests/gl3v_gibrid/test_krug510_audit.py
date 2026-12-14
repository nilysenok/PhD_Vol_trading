"""Independent K513 energy share, memory and strict historical-clock tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit510',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug510.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def test_uncentered_explained_energy_one_and_negative_loading():
 r=np.ones((24,17))*np.arange(1.,18.);np.testing.assert_allclose(a.shares(r),1.,rtol=1e-12,atol=1e-14)
 u=np.arange(1.,25.);r=np.repeat((-u)[:,None],17,axis=1);r[:,0]=u;np.testing.assert_allclose(a.shares(r),1.,rtol=1e-12,atol=1e-14)


def test_orthogonality_zero_market_and_zero_own_energy():
 u=np.r_[np.ones(12),-np.ones(12)];r=np.ones((24,17));r[:,0]=u;assert a.shares(r)[0]==0
 r=np.repeat(u[:,None],17,axis=1);r[:,9:]*=-1;assert a.shares(r)[0]==0
 r[:,0]=0;assert a.shares(r) is None


def test_share_permutation_scale_and_exclusion_of_own():
 r=np.random.default_rng(42).normal(size=(37,17));s=a.shares(r);order=np.random.default_rng(3).permutation(17);np.testing.assert_allclose(a.shares(r[:,order]),s[order],rtol=1e-12,atol=1e-14);np.testing.assert_allclose(a.shares(r*-8),s,rtol=1e-12,atol=1e-14)
 own=r.copy();own[:,0]*=100;np.testing.assert_allclose(a.shares(own)[0],s[0],rtol=1e-12,atol=1e-14);assert ((s>=0)&(s<=1)).all()


def frame(matrix):
 return pd.DataFrame([(ticker,t,value) for j,ticker in enumerate(a.bars.bars.TICKERS) for t,value in zip(pd.date_range('2000-01-01 10:00',periods=len(matrix),freq='10min'),matrix[:,j])],columns=['ticker','timestamp','r'])

def test_common_bars_and_RV_eligibility_is_individual():
 p=frame(np.ones((24,17)));share=a.daily(p);assert len(share)==17 and a.daily(p.drop(index=0)).empty
 rv=share[['ticker','date']].assign(rv=0.);rv.loc[:1,'rv']=[1.,2.];hist=a.decompose(share,rv);assert len(hist)==2;np.testing.assert_allclose(hist.H+hist.I,hist.rv,rtol=1e-12,atol=1e-14)
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]],ignore_index=True))


def test_three_memory_formulas_s1_s0_and_population_variance():
 for h in (1,5,22):
  np.testing.assert_allclose(a.estimate(np.full(252,.3),np.full(252,.7),h),1.,rtol=1e-12,atol=1e-14)
  H=np.linspace(1.,3.,252);w=a.previous.weights(h);z=w*w/sum(w*w);got=a.estimate(H,np.zeros(252),h);np.testing.assert_allclose(got,[sum(w*H),sum(z*H),sum(w*H)],rtol=1e-12,atol=1e-14)
  I=np.tile([1.,9.],126);root=np.sqrt(I);got=a.estimate(np.zeros(252),I,h);np.testing.assert_allclose(got,[5.,sum(w*I),sum(w*root)**2+1.],rtol=1e-12,atol=1e-14)


def test_252_past_dates_only_cold_fallback_and_future_mutation():
 dates=pd.date_range('2014-01-01',periods=270,freq='B');p=pd.DataFrame({'ticker':'A','date':dates,'H':np.linspace(.1,1.,270),'I':np.linspace(.2,2.,270)});cut=dates[260];q=pd.DataFrame({'ticker':['A','A','A'],'date':[dates[251],dates[252],cut]});U=np.array([5.,6.,7.]);changed=p.copy();changed.loc[changed.date>=cut,['H','I']]*=100;older=p.copy();older.loc[older.index<8,['H','I']]*=100
 for h in (1,5,22):
  X,r,d=a.levels(p,q,U,h);np.testing.assert_array_equal(X[0],[5.]*3);assert not r[0] and np.isnat(d[0]);np.testing.assert_allclose(X[1],a.estimate(p.H.iloc[:252].to_numpy()[::-1],p.I.iloc[:252].to_numpy()[::-1],h),rtol=1e-12,atol=1e-14)
  for history in (changed,p.loc[p.date<cut]):
   x,rr,dd=a.levels(history,q,U,h);np.testing.assert_array_equal(X,x);np.testing.assert_array_equal(r,rr);np.testing.assert_array_equal(d,dd)
  x,rr,dd=a.levels(older,q.iloc[2:].reset_index(drop=True),U[2:],h);np.testing.assert_array_equal(X[2:],x)


def test_future_bar_changes_do_not_change_past_energy_rows():
 first=frame(np.random.default_rng(2).normal(size=(24,17)));second=frame(np.ones((24,17)));second['timestamp']+=pd.Timedelta(days=1);daily=a.daily(pd.concat([first,second],ignore_index=True));old=a.daily(first);pd.testing.assert_frame_equal(daily.loc[daily.date.eq('2000-01-01')].reset_index(drop=True),old,check_exact=True)


def test_preserved_cash_and_exact_cold_using_fixed_previous_mix():
 p=pd.DataFrame({'w':[.25,.25],'f_harj':[2.,2.],'L':[4.,4.],'C':[1.1,1.1],'M':[.9,.9],'D':[.4,.4]});U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();p[a.BASE]=p.C*(p.M*U+p.D);p.loc[0,a.BASE]=np.nextafter(p.loc[0,a.BASE],np.inf);X=np.repeat(U[:,None],3,axis=1);X[1]*=2
 for j in range(3):
  F,B,b=a.previous.prediction(p,X,np.array([False,True]),j);assert F[0]==p[a.BASE].iloc[0] and B[0]==0;np.testing.assert_allclose(F[1]-p.C.iloc[1]*p.M.iloc[1]*(.75*U[1]+.25*X[1,j]),p.C.iloc[1]*p.D.iloc[1],rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(np.delete(b,j,axis=1),0.)


def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='explicit root permission'):a.audit()
