"""Independent K510 weight orientation, split risk and strict asof tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit507',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug507.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def test_exact_kernel_normalization_orientation_and_horizon():
 for h in (1,5,22):
  w=a.weights(h);np.testing.assert_allclose(w.sum(),1.,rtol=1e-12,atol=1e-14);assert np.all(np.diff(w)<0)
  ratio=((h+251.5)*251.5**.6)/((h+.5)*.5**.6);np.testing.assert_allclose(w[0]/w[-1],ratio,rtol=1e-12,atol=1e-14);assert w[0]**2/np.sum(w*w)>w[0]
 assert a.weights(22)[0]<a.weights(1)[0]


def test_constant_level_no_jump_all_jump_and_partial_jump():
 rv=np.ones(252)*.004
 for J in (np.zeros(252),rv,rv*.4):
  for h in (1,5,22):np.testing.assert_allclose(a.estimate(rv,J,h),[.004]*3,rtol=1e-12,atol=1e-14)


def test_manual_three_formulas_and_recent_jump_shorter_memory():
 J=np.zeros(252);J[0]=99.;rv=1+J
 for h in (1,5,22):
  w=a.weights(h);log=np.log(rv);m=sum(w*log);v=sum(w*(log-m)**2);got=a.estimate(rv,J,h)
  np.testing.assert_allclose(got,[np.exp(m+v/2),1+99/252,1+99*w[0]**2/sum(w*w)],rtol=1e-12,atol=1e-14)
  old=a.estimate(rv[::-1],J[::-1],h);assert got[0]>old[0] and got[2]>old[2];np.testing.assert_allclose(got[1],old[1],rtol=1e-12,atol=1e-14)


def test_input_bounds_no_jump_fill_or_floor_and_units():
 rv=np.exp(np.linspace(-4,1,252));J=rv*np.linspace(0,1,252)
 for h in (1,5,22):np.testing.assert_allclose(a.estimate(rv*16,J*16,h),a.estimate(rv,J,h)*16,rtol=1e-12,atol=1e-14)
 for bad in (J-100,J+100,np.full(252,np.nan)):
  with pytest.raises(AssertionError):a.estimate(rv,bad,5)
 raw=pd.DataFrame({'ticker':['A']*3,'date':pd.date_range('2014-01-01',periods=3),'rv':[0.,1.,2.],'jump':[0.,np.nan,1.]})
 with pytest.raises(AssertionError):a.normalize(raw)
 raw.loc[1,'jump']=0;assert len(a.normalize(raw))==2


def history():
 dates=pd.date_range('2014-01-01',periods=270,freq='B');return pd.DataFrame({'ticker':'A','date':dates,'rv':np.linspace(.1,2.,270),'jump':0.})


def test_last252_positive_past_and_no_seven_day_expiry():
 p=history();days=p.date.to_numpy();q=pd.DataFrame({'ticker':['A']*3,'date':[days[251],days[252],pd.Timestamp(days[-1])+pd.Timedelta(days=100)]});U=np.array([5.,6.,7.]);X,r,d=a.level(p,q,U,5)
 np.testing.assert_array_equal(X[0],[5.]*3);assert not r[0] and np.isnat(d[0]);assert r[1] and d[1]==days[251];np.testing.assert_allclose(X[1],a.estimate(p.rv.iloc[:252].to_numpy()[::-1],np.zeros(252),5),rtol=1e-12,atol=1e-14)
 assert r[2] and d[2]==days[-1];np.testing.assert_allclose(X[2],a.estimate(p.rv.iloc[-252:].to_numpy()[::-1],np.zeros(252),5),rtol=1e-12,atol=1e-14)


def test_future_and_older_than_window_do_not_change_fixed_queries():
 p=history();cut=p.date.iloc[260];q=pd.DataFrame({'ticker':['A'],'date':[cut]});U=np.ones(1);future=p.copy();future.loc[future.date>=cut,'rv']*=100;old=p.copy();old.loc[old.index<8,'rv']*=100
 for h in (1,5,22):
  X,r,d=a.level(p,q,U,h)
  for changed in (future,old,p.loc[p.date<cut]):
   x,rr,dd=a.level(changed,q,U,h);np.testing.assert_array_equal(X,x);np.testing.assert_array_equal(r,rr);np.testing.assert_array_equal(d,dd)


def test_cash_protection_coefficients_and_exact_cold_F0():
 p=pd.DataFrame({'w':[.25,.25],'f_harj':[2.,2.],'L':[4.,4.],'C':[1.1,1.1],'M':[.9,.9],'D':[.4,.4]});U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();p[a.BASE]=p.C*(p.M*U+p.D);p.loc[0,a.BASE]=np.nextafter(p.loc[0,a.BASE],np.inf);X=np.repeat(U[:,None],3,axis=1);X[1]*=2
 for j in range(3):
  F,B,b=a.prediction(p,X,np.array([False,True]),j);assert F[0]==p[a.BASE].iloc[0] and B[0]==0
  np.testing.assert_allclose(F[1]-p.C.iloc[1]*p.M.iloc[1]*(.75*U[1]+.25*X[1,j]),p.C.iloc[1]*p.D.iloc[1],rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(np.delete(b,j,axis=1),0.);np.testing.assert_allclose(b[:,j],.25*p.C*p.M,rtol=1e-12,atol=1e-14)


def test_card_relative_scenarios_without_cash():
 for delta,ratio,potential in ((.4,1.1,.00047),(-.2,.95,.00013),(.8,1.2,.00177)):
  np.testing.assert_allclose(.75+.25*(1+delta),ratio,rtol=1e-12,atol=1e-14);assert float(f'{.1*(ratio-1-np.log(ratio)):.5f}')==potential


def test_explicit_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='explicit root permission'):a.audit()
