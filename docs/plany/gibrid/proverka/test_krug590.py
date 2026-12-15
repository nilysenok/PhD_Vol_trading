"""Independent K593 mathematical, causal and optimisation synthetic gate."""
import unittest
from math import fsum
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
import krug590 as a

class Cases(unittest.TestCase):
 def test_empty(self):
  p=a.projection(np.empty((0,4)),np.array([]));self.assertEqual(p['mask'],0);self.assertFalse(p['ready']);self.assertEqual(a.slope([],[],prior=.7),0.)
 def test_constant_t(self):
  rng=np.random.default_rng(42);W=np.column_stack([np.ones(100),np.zeros(100),rng.normal(size=(100,2))]);x=rng.normal(size=100);p=a.projection(W,x);self.assertEqual(p['keep'],[0,2,3]);self.assertEqual(p['gamma'][1],0);self.assertTrue(p['ready'])
 def test_linear_x(self):
  W=np.column_stack([np.ones(20),np.arange(20)%2,np.arange(20),np.arange(20)**2]);x=W@np.array([.1,.2,.3,.04]);p=a.projection(W,x);self.assertFalse(p['ready']);np.testing.assert_allclose(W@p['gamma'],x,atol=1e-12)
 def test_orthogonality(self):
  rng=np.random.default_rng(1);W=np.column_stack([np.ones(100),rng.integers(0,2,100),rng.normal(size=(100,2))]);x=rng.normal(size=100);p=a.projection(W,x);np.testing.assert_allclose(W.T@(x-W@p['gamma']),0.,atol=5e-14)
 def test_rank_strict(self):
  A=np.diag([1.,1e-7]);self.assertEqual(a.rank_columns(A),[0]);self.assertEqual(a.rank_columns(np.diag([1.,1.00001e-7])),[0,1])
 def test_rank_fewer_rows(self):self.assertLessEqual(len(a.rank_columns(np.ones((1,4)))),1)
 def test_identity_loss(self):
  y,A,B,u,beta=1.4,.7,1.3,-.4,.8;Z=y*(1/A+1/B)/2
  def L(f):r=y/f;return r-np.log(r)-1
  d=(L(A*np.exp(beta*u))-L(A)+L(B*np.exp(beta*u))-L(B))/2
  self.assertAlmostEqual(d,Z*np.expm1(-beta*u)+beta*u,places=14)
 def test_zero_label(self):
  self.assertTrue(np.isfinite(a.slope(np.array([-1.,.2]),np.zeros(2))))
 def test_boundary_zero(self):self.assertEqual(a.slope([1.],[.5]),0.)
 def test_boundary_one(self):self.assertEqual(a.slope(np.ones(1000),np.ones(1000)*100),1.)
 def test_stationarity(self):
  rng=np.random.default_rng(6)
  for _ in range(20):
   u=rng.normal(size=100);z=np.exp(rng.normal(size=100));w=rng.uniform(.1,2,size=100);b=.3;beta=a.slope(u,z,w,b)
   fun=lambda x:fsum(w*(z*np.expm1(-x*u)+x*u))+11*(x-b)**2
   ref=minimize_scalar(fun,bounds=(0,1),method='bounded',options={'xatol':1e-14})
   self.assertLessEqual(fun(beta),ref.fun+1e-12)
   grad=fsum(w*u*(1-z*np.exp(-beta*u)))+22*(beta-b)
   if 0<beta<1:self.assertLess(abs(grad),2e-13)
 def test_penalty(self):
  u=np.array([.5,1.]);z=np.array([2.,3.]);x=a.slope(u,z);self.assertTrue(0<x<1);self.assertLess(x,a.slope(np.tile(u,20),np.tile(z,20)))
 def test_prior_empty_G(self):self.assertEqual(a.slope([],[],prior=1.),0.)
 def frame(self):
  names=list(a.TICKERS);p=pd.DataFrame(dict(ticker=[names[0],names[0],names[1]],tp=pd.to_datetime(['2015-02-01','2015-02-02','2015-02-01']),e=[.2,.7,-.3],x=[.4,.9,-.6],d=[.2,.2,-.3],Z=[2.,1.1,.8]));return p
 def test_date_balanced_D(self):
  p=self.frame();f=a.fit_family(p,'e');expected=a.slope(p.e,p.Z,np.array([.5,1,.5]));self.assertEqual(f[a.TICKERS[0]]['D'],expected);self.assertNotEqual(expected,a.slope(p.e,p.Z))
 def test_exclude_recipient_G(self):
  p=self.frame();f=a.fit_family(p,'e');t=a.TICKERS[0];own=p[p.ticker.eq(t)];other=p[~p.ticker.eq(t)];prior=a.slope(other.e,other.Z);self.assertEqual(f[t]['G'],a.slope(own.e,own.Z,prior=prior))
 def test_zero_rows_keep_denom(self):
  p=self.frame();p.loc[0,'e']=0;f=a.fit_family(p,'e');d=a.slope(p.e,p.Z,np.array([.5,1,.5]));self.assertEqual(f[a.TICKERS[0]]['D'],d)
 def test_nested_empty(self):
  p=pd.DataFrame(columns=['Z','e',*a.WCOL]);delta,eta=a.nested(p);np.testing.assert_array_equal(delta,0);self.assertEqual(eta,0.)
 def test_nested_ridge(self):
  rng=np.random.default_rng(5);W=np.column_stack([np.ones(40),rng.integers(0,2,40),rng.normal(size=(40,2))]);p=pd.DataFrame(W,columns=a.WCOL);p['Z']=np.exp(rng.normal(size=40));p['e']=rng.normal(size=40);delta,eta=a.nested(p)
  np.testing.assert_allclose((W.T@W+22*np.eye(4))@delta,W.T@(p.Z.to_numpy()-1),atol=3e-14);self.assertTrue(0<=eta<=1)
 def test_nested_no_extra_rank(self):
  p=pd.DataFrame(dict(w0=np.ones(30),w1=np.zeros(30),w2=np.arange(30),w3=np.arange(30)**2,Z=np.ones(30),e=np.ones(30)));self.assertEqual(a.nested(p)[1],0.)
 def test_maturity_and_request_clocks(self):
  # The condition for gamma has no tp or outcome and excludes query s itself.
  s=pd.to_datetime(['2015-01-01','2015-01-02','2015-01-03']);c=pd.Timestamp('2015-01-03');x=np.array([.2,.4,100.]);W=np.column_stack([np.ones(3),np.zeros((3,3))]);p=a.projection(W[s<c],x[s<c]);self.assertLessEqual(abs(p['gamma'][0]-.3),1e-14+1e-12*.3)
 def test_no_current_data(self):
  rng=np.random.default_rng(42);W=np.column_stack([np.ones(50),rng.integers(0,2,50),rng.normal(size=(50,2))]);x=rng.normal(size=50);p=a.projection(W[:40],x[:40]);W[40:]=1e10;x[40:]=1e20;z=a.projection(W[:40],x[:40]);np.testing.assert_array_equal(p['gamma'],z['gamma'])
 def test_clip_no_dividend(self):
  U,M,C,D=2.,3.,4.,5.;u=10.;m=np.exp(np.clip(u,-np.log(2),np.log(2)));self.assertEqual(m,2);self.assertEqual(C*(M*U*m+D),68.)

if __name__=='__main__':unittest.main()

def test_training_no_current_or_future_and_drop():
 p=pd.DataFrame(dict(tp=pd.to_datetime(['2015-03-01','2015-03-02','2015-03-03','2015-03-01']),rv=[0.,2.,3.,1.],drop_train=[False,False,False,True],active=True,archive_ready=True,A5=1.,A22=2.))
 c=pd.Timestamp('2015-03-02');before=a.mature_archive(p,c);assert len(before)==1 and before.rv.iloc[0]==0
 cut=p[p.tp<c].copy();pd.testing.assert_frame_equal(before,a.mature_archive(cut,c))
 future=p.tp>=c;p.loc[future,['rv','A5','A22']]=1000
 pd.testing.assert_frame_equal(before,a.mature_archive(p,c))

def fake_query():
 return pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-03']),h=[1],B=[1.],A5=[2.],A22=[1.],t5=[1.],t22=[1.],t63=[1.],x5=[1.],x22=[1.],x63=[1.],N1=[22.],N2=[22.]))

def test_encoded_ignores_outcomes_and_absence_B():
 q=fake_query();P=np.ones((1,3))*1.2;T=np.ones_like(P);first=a.encoded(q,P,T)
 q['rv']=1e10;q['tp']=pd.Timestamp('2099-01-01');pd.testing.assert_frame_equal(first,a.encoded(q,P,T))
 q.B=0;assert not a.encoded(q,P,T).active.any()

def fake_model_and_source(q,ready=True):
 from unittest.mock import patch
 records={}
 for k in a.K:
  records[1,k,a.TICKERS[0]]=dict(projection=dict(ready=ready,gamma=np.zeros(4)),slopes={u:{m:.5 for m in ['I','G','D']} for u in ['e','x','d']},delta=np.array([.1,0.,0.,0.]),eta=.5)
 P=np.ones((len(q),3))*1.2;T=np.ones_like(P);z=np.ones(len(q));arg=np.zeros((len(q),3,3))
 return (None,records),patch.object(a.source,'predict',return_value=(P,z,z,T,T,np.ones_like(P,dtype=bool),arg))

def test_unready_gamma_returns_all_controls():
 q=fake_query();model,patch=fake_model_and_source(q,False)
 with patch:result=a.predict(q,model)
 np.testing.assert_array_equal(result[7],1.);assert not result[9].any()

def test_no_B_returns_all_controls():
 q=fake_query();q.B=0;model,patch=fake_model_and_source(q,True)
 with patch:result=a.predict(q,model)
 np.testing.assert_array_equal(result[7],1.);assert not result[8].any()

def test_nested_output_clips_and_flip():
 q=fake_query();model,patch=fake_model_and_source(q,True)
 for rec in model[1].values():rec['projection']['gamma']=np.array([10.,0.,0.,0.])
 with patch:result=a.predict(q,model)
 cube=result[7];assert (cube>=.5).all() and (cube<=2).all();assert result[10].all() and result[11].all()

def test_continuous_identity_source_T():
 q=fake_query();model,patch=fake_model_and_source(q,True)
 for rec in model[1].values():rec['slopes']={u:{m:0. for m in ['I','G','D']} for u in ['e','x','d']}
 with patch:result=a.predict(q,model)
 np.testing.assert_array_equal(result[0],result[3])

def test_projection_uses_unlabelled_queries_and_strict_s_cutoff():
 from unittest.mock import patch
 rng=np.random.default_rng(59);n=20;ticker=a.TICKERS[0];dates=pd.date_range('2015-01-01',periods=n)
 req=pd.DataFrame(dict(ticker=ticker,date=dates,h=1,k=5,x=rng.normal(size=n),active=True,w0=1.,w1=np.arange(n)%2,w2=rng.normal(size=n),w3=rng.normal(size=n)))
 hist=req.copy();hist['tp']=pd.NaT;hist.loc[:4,'tp']=pd.date_range('2015-01-03',periods=5);hist['rv']=1.;hist['A5']=1.;hist['A22']=2.;hist['archive_ready']=True;hist['drop_train']=False;hist['d']=0.;hist['e']=hist.x
 context=dict(requests=req,history=hist,fitted={});cut=pd.Timestamp('2015-02-01')
 with patch.object(a,'source_model',return_value=None):model=a.fitted(context,cut)
 rec=model[1][1,5,ticker];assert rec['projection']['nx']==20 and rec['n']==5
 altered=req.copy();altered.loc[n]=dict(ticker=ticker,date=cut,h=1,k=5,x=1e20,active=True,w0=1.,w1=1.,w2=1e20,w3=1e20)
 ctx=dict(requests=altered,history=hist,fitted={})
 with patch.object(a,'source_model',return_value=None):second=a.fitted(ctx,cut)
 np.testing.assert_array_equal(rec['projection']['gamma'],second[1][1,5,ticker]['projection']['gamma'])

def test_large_negative_u_with_zero_and_small_response():
 assert a.slope(np.array([-1e4]),np.array([0.]))==1.
 beta=a.slope(np.array([-1e4]),np.array([1e-300]));assert 0<beta<1
 # An independently evaluated Decimal derivative checks the tiny-Z exponential branch.
 from decimal import Decimal,localcontext
 with localcontext() as c:
  c.prec=80;b=Decimal.from_float(beta);u=Decimal(-10000);z=Decimal.from_float(1e-300)
  grad=u*(1-z*(-b*u).exp())+22*b
  assert abs(grad)<Decimal('1e-7')

def test_product_control_rejects_nonfinite():
 import pytest
 with pytest.raises(ArithmeticError):a.product(np.array([[np.inf]]),np.ones(1))

def test_product_control_all_sizes():
 rng=np.random.default_rng(590)
 for n in (33,64,100,777,2000):
  W=rng.normal(size=(n,4));b=rng.normal(size=4)
  for A,B in [(W,b),(W.T,np.ones(n)),(W.T,W)]:
   actual=a.product(A,B);direct=np.einsum('ij,j->i',A,B) if B.ndim==1 else np.einsum('ik,kj->ij',A,B)
   np.testing.assert_allclose(actual,direct,rtol=1e-12,atol=1e-14)
