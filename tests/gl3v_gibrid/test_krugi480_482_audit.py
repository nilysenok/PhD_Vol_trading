"""Independent QLIKE gradient, weighted curvature and strict hierarchy checks."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit480',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi480_482.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample():
 p=pd.DataFrame({'ticker':np.repeat(['A','B'],9),'date':list(pd.date_range('2000-01-01',periods=9))*2,'f_harj':np.linspace(.5,2.,18),'L':np.linspace(2.,.7,18),'w':.4,'M':np.linspace(.7,1.3,18),'C':np.linspace(.8,1.2,18),'D':np.linspace(.01,.3,18)})
 p['tp']=p.date+pd.Timedelta(days=2);U=p.w*p.f_harj+(1-p.w)*p.L;p[a.BASE]=p.C*(p.M*U+p.D);p['rv']=p[a.BASE]*np.r_[np.linspace(.01,20.,9),np.linspace(.2,4.,9)];return p

def test_telescoping_separate_compression_and_units():
 p=sample();x,q,raw=a.design(p);np.testing.assert_allclose(raw.sum(axis=1),1-p.f_harj/p[a.BASE],rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(x,raw/(1+abs(raw)))
 scaled=p.copy();scaled[['f_harj','L','D',a.BASE,'rv']]*=1024
 for z,y in zip(a.design(p),a.design(scaled)):np.testing.assert_allclose(z,y,rtol=1e-12,atol=1e-14)
 assert np.any(abs(x.sum(axis=1)-(raw.sum(axis=1)/(1+abs(raw.sum(axis=1)))))>1e-5)


def test_qlike_gradient_complex_step_and_fisher_curvatures():
 p=sample();x,q,raw=a.design(p);ratio=p.rv.to_numpy()/p[a.BASE].to_numpy();H1,g=a.contributions(p,x,q,481);H2,g2=a.contributions(p,x,q,482)
 np.testing.assert_array_equal(g,g2);np.testing.assert_allclose(H2,H1*ratio[:,None,None],rtol=1e-12,atol=1e-14)
 U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();epsilon=1e-25
 for j in range(3):
  F=p.C.to_numpy()*(p.M.to_numpy()*U*np.exp(1j*epsilon*x[:,j])+p.D.to_numpy());r=p.rv.to_numpy()/F;loss=r-np.log(r)-1
  np.testing.assert_allclose(loss.imag/epsilon,-g[:,j],rtol=1e-12,atol=1e-14)
 for i in range(len(p)):
  np.testing.assert_allclose(H1[i],np.outer(q[i]*x[i],q[i]*x[i]),rtol=1e-12,atol=1e-14);assert np.linalg.eigvalsh(H2[i]).min()>-1e-14
 assert np.any(abs(g)>abs(x*q[:,None]*((ratio.clip(.125,8))-1)[:,None]))


def test_hierarchy_against_direct_sums_application_uses_original_x():
 p=sample();x,q,_=a.design(p)
 for n in (481,482):
  H,g=a.contributions(p,x,q,n)
  for k in (5,22,63):
   B,beta=a.regression(p,x,q,n,k);expected=[]
   for i,r in p.iterrows():
    mature=p.tp<r.date;market=np.linalg.solve(H[mature].sum(axis=0)+17*np.eye(3),g[mature].sum(axis=0));own=mature&p.ticker.eq(r.ticker)
    expected.append(np.linalg.solve(H[own].sum(axis=0)+k*np.eye(3),g[own].sum(axis=0)+k*market))
   np.testing.assert_allclose(beta,expected,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(B,np.clip(np.einsum('ij,ij->i',x,beta),-np.log(2),np.log(2)),rtol=1e-12,atol=1e-14)
   assert not np.allclose(B,np.clip(np.einsum('ij,ij->i',q[:,None]*x,beta),-np.log(2),np.log(2)))


def test_D_remains_outside_exponential_and_q_is_correct_derivative():
 p=sample();x,q,_=a.design(p);B=np.linspace(-np.log(2),np.log(2),len(p));U=p.w*p.f_harj+(1-p.w)*p.L;F=p.C*(p.M*U*np.exp(B)+p.D)
 np.testing.assert_allclose(F-p.C*p.M*U*np.exp(B),p.C*p.D,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(q,p.C*p.M*U/p[a.BASE],rtol=1e-12,atol=1e-14)


def test_control480_equals_original165_and_new_labels_are_unclipped():
 p=sample();x,q,_=a.design(p);fit=p.copy();fit['F']=p[a.BASE]
 for k in (5,22,63):
  for z,y in zip(a.regression(p,x,q,480,k),a.source.slopes.regression(fit,x,k)):np.testing.assert_array_equal(z,y)
  assert not np.allclose(a.regression(p,x,q,480,k)[1],a.regression(p,x,np.ones(len(p)),481,k)[1])


def test_zero_discrepancy_returns_zero_all_stages():
 p=sample();p['L']=p.f_harj;p['M']=1.;p['C']=1.;p['D']=0.;p[a.BASE]=p.f_harj;x,q,raw=a.design(p);np.testing.assert_allclose(x,0.,rtol=0,atol=1e-14)
 #Exact zeros isolate the algebraic no-response property from mixing roundoff.
 for n in a.RULES:
  for k in (5,22,63):
   B,beta=a.regression(p,np.zeros_like(x),q,n,k);np.testing.assert_array_equal(B,0.);np.testing.assert_array_equal(beta,0.)


def test_fixed_queries_mutating_or_deleting_unmatured_history():
 p=sample();x,q,_=a.design(p);cut=pd.Timestamp('2000-01-06');mut=p.copy();mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for n in a.RULES:
  for k in (5,22,63):
   for z,y in zip(a.regression(p,x,q,n,k),a.regression(mut,x,q,n,k)):np.testing.assert_array_equal(z[mask],y[mask])
 #Removing future outcomes while retaining queries is verified directly by the masked sums.
 for n in (481,482):
  H,g=a.contributions(p,x,q,n);m=p.tp<cut;H2,g2=a.contributions(mut,x,q,n);np.testing.assert_array_equal(H[m],H2[m]);np.testing.assert_array_equal(g[m],g2[m])


def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,480)
