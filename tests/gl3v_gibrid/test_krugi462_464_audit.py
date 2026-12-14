"""Independent frozen learning geometry across nonoverlapping sector windows."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit462',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi462_464.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample(n=85):
 rng=np.random.default_rng(42);H=rng.normal(size=(n,9));factor=rng.normal(size=n)
 for j in range(7):H[:,j]+=(j+1)*factor/3
 H[:,8]+=2*factor+3*H[:,7];return H

def reference(H,h,n):
 T=H[:63];A=T[:,7];loading=np.array([np.linalg.lstsq(A[:,None],T[:,j],rcond=None)[0][0] for j in range(9)]);R=T-A[:,None]*loading;S=np.r_[np.sqrt(np.mean(R[:,:7]**2,axis=0)),np.sqrt(np.mean(R[:,8]**2))]
 Z=R[:,:7]/S[:7];u=R[:,8]/S[7];b=np.linalg.lstsq(np.vstack([Z,np.eye(7)]),np.r_[u,np.zeros(7)],rcond=None)[0]
 total=H-H[:,7,None]*loading;f=(total[:,:7]/S[:7])@b;e=total[:,8]/S[7]-f;diag=np.sum((total[:,:7]/S[:7]*b)**2,axis=1)
 if n==462:V=np.column_stack([f*f,e*e,2*f*e])
 elif n==463:V=np.column_stack([np.maximum(f,0)**2,np.minimum(f,0)**2,f*f-diag])
 else:V=np.column_stack([e*e,np.maximum(2*f*e,0),np.minimum(2*f*e,0)])
 D=V[63:].mean(axis=0)-V[:63].mean(axis=0);return D/(1+abs(D))

def test_independent_lstsq_reference_all_channels_and_horizons():
 H=sample()
 for h in (1,5,22):
  for n in a.RULES:np.testing.assert_allclose(a.projection(H[:63+h],h,n),reference(H[:63+h],h,n),rtol=1e-12,atol=1e-14)

def test_training_frozen_when_last_h_change_and_no_refitting_rms():
 H=sample();p=a.train(H[:63]);changed=H.copy();changed[63:]*=20
 for left,right in zip(p,a.train(changed[:63])):np.testing.assert_array_equal(left,right)
 first=a.apply(H,p);second=a.apply(changed,p)
 for x,y in zip(first,second):np.testing.assert_array_equal(x[:63],y[:63])
 np.testing.assert_allclose(second[0][63:],20*first[0][63:],rtol=1e-12,atol=1e-14)
 # Test-window amplitude must survive; it is not standardized by its own energy.
 assert any(abs(a.projection(changed,22,462)-a.projection(H,22,462))>1e-3)

def test_variance_and_signed_cross_decompositions_before_compression():
 H=sample();f,e,d,u=a.apply(H,a.train(H[:63]));V=a.mechanisms(f,e,d,462);split=a.mechanisms(f,e,d,463);cross=a.mechanisms(f,e,d,464)
 np.testing.assert_allclose(V.sum(axis=1),u*u,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(split[:,:2].sum(axis=1),f*f,rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(split[:,2],f*f-d);np.testing.assert_array_equal(cross[:,0],e*e)
 np.testing.assert_array_equal(cross[:,1]+cross[:,2],2*f*e);assert (cross[:,1]>=0).all() and (cross[:,2]<=0).all()
 raw=V[63:].mean(axis=0)-V[:63].mean(axis=0);np.testing.assert_allclose(a.projection(H,22,462),raw/(1+abs(raw)),rtol=1e-12,atol=1e-14)


def test_unit_rescaling_and_extra_market_exposure_invariance():
 H=sample();scale=np.array([2,4,8,16,.5,.25,32,8,4.]);added=np.array([1,-.5,2,.1,-.3,1.7,-2.,0,4.])
 for n in a.RULES:
  for h in (1,5,22):
   expected=a.projection(H[:63+h],h,n)
   np.testing.assert_allclose(a.projection(H[:63+h]*scale,h,n),expected,rtol=1e-12,atol=1e-14)
   np.testing.assert_allclose(a.projection(H[:63+h]+H[:63+h,7,None]*added,h,n),expected,rtol=1e-12,atol=1e-14)

def test_only_training_zero_energies_invalidate_not_last_h_zeros():
 H=sample();bad=[]
 z=H.copy();z[:63,7]=0;bad.append(z)
 z=H.copy();z[:63,0]=z[:63,7];bad.append(z)
 z=H.copy();z[:63,8]=z[:63,7];bad.append(z)
 for z in bad:
  assert a.train(z[:63]) is None
  for n in a.RULES:np.testing.assert_array_equal(a.projection(z,22,n),0.)
 good=H.copy();good[63:]=0
 assert a.train(good[:63]) is not None
 for n in a.RULES:assert np.any(a.projection(good,22,n)!=0)


def test_exact_63_plus_h_window_strict_query_and_source_age():
 H=sample(100);days=pd.date_range('2000-01-01',periods=100,freq='2D');panels={'A':pd.DataFrame(H,index=days)}
 for h in (1,5,22):
  q=pd.DataFrame({'ticker':['A']*5,'date':[days[63+h-1],days[63+h],days[90],days[-1]+pd.Timedelta(days=7),days[-1]+pd.Timedelta(days=8)]})
  for n in a.RULES:
   x,d=a.query_features(q,panels,h,n);assert not x[0].any() and np.isnat(d[0]);np.testing.assert_array_equal(x[1],a.projection(H[:63+h],h,n));assert d[1]==days[63+h-1].to_datetime64()
   np.testing.assert_array_equal(x[2],a.projection(H[90-63-h:90],h,n));np.testing.assert_array_equal(x[-1],0.);assert d[-1]==d[-2]==days[-1].to_datetime64()


def test_future_mutation_deletion_fixed_queries_preserve_predictions():
 H=sample(120);days=pd.date_range('2000-01-01',periods=120);panel=pd.DataFrame(H,index=days);cut=days[100];q=pd.DataFrame({'ticker':['A'],'date':[cut]});changed=panel.copy();changed.loc[changed.index>=cut]=1e10
 for n in a.RULES:
  for h in (1,5,22):
   x,d=a.query_features(q,{'A':panel},h,n)
   for p in (changed,panel.loc[panel.index<cut]):
    y,e=a.query_features(q,{'A':p},h,n);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_outer_regression_matured_tp_strictly_less_than_query():
 p=pd.DataFrame({'ticker':['A']*8,'date':pd.date_range('2000-01-01',periods=8),'tp':pd.date_range('2000-01-02',periods=8),'rv':np.linspace(.5,2.,8),'F':np.ones(8)});X=np.random.default_rng(2).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,462)
