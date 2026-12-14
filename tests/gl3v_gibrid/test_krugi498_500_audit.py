from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked498',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi498_500.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample(n=60):
 rng=np.random.default_rng(413);x=rng.normal(size=(n,3))*.4;R=rng.uniform(.4,2,n);T=rng.uniform(0,.3,n);rv=rng.uniform(.1,5,n);weight=rng.uniform(.5,2,n);return x,R,T,rv,weight

def objective(x,b,R,T,rv,w,prior,k):
 F=a.prediction(x,b,R,T)[0];z=rv/F;return np.sum(w*(z-np.log(z)-1))+k*np.sum((b-prior)**2)/2

def test_gradient_by_direct_finite_difference_and_positive_hessian():
 x,R,T,rv,w=sample();b=np.array([.1,-.15,.2]);prior=np.array([.04,.02,-.1]);g,H,_=a.derivatives(x,b,R,T,rv,w,prior,22);eps=1e-6
 expected=np.array([(objective(x,b+eps*e,R,T,rv,w,prior,22)-objective(x,b-eps*e,R,T,rv,w,prior,22))/(2*eps) for e in np.eye(3)])
 np.testing.assert_allclose(g,expected,rtol=2e-8,atol=2e-8);assert np.linalg.eigvalsh(H).min()>=22

def test_clipping_boundaries_derivative_zero_and_dividend_protection():
 x=np.eye(3);R=np.array([1.,2.,3.]);T=np.array([4.,5.,6.]);b=np.array([-a.LN2,a.LN2,a.LN2+1]);F,q,B=a.prediction(x,b,R,T)
 np.testing.assert_array_equal(q,0.);np.testing.assert_allclose(F,[4.5,9.,12.],rtol=1e-12,atol=1e-14)
 g,H,_=a.derivatives(x,b,R,T,F*2,np.ones(3),b,5);np.testing.assert_array_equal(g,0.);np.testing.assert_array_equal(H,5*np.eye(3))


def test_stable_loss_change_decimal_near_zero_and_large_changes():
 for delta in [0.,1e-15,-1e-15,1e-8,-1e-8,.4,-.4]:
  old=np.array([1.,2.]);new=old*(1+delta);rv=np.array([1.,2.00001]);w=np.array([2.,3.]);b=np.array([.1,.2,.3]);c=b+delta;prior=np.zeros(3)
  actual=a.loss_change(old,new,rv,w,b,c,prior,5)
  with localcontext() as ctx:
   ctx.prec=70;D=Decimal.from_float;total=Decimal(0)
   for f,g,v,weight in zip(old,new,rv,w):
    z0=D(float(v))/D(float(f));z1=D(float(v))/D(float(g));total+=D(float(weight))*(z1-z1.ln()-z0+z0.ln())
   total+=Decimal(5)/2*sum((D(float(v))-D(float(p)))**2-(D(float(u))-D(float(p)))**2 for u,v,p in zip(b,c,prior))
  assert abs(float(actual)-float(total))<=1e-17*max(abs(float(total)),1e-20)


def test_armijo_descent_and_one_six_step_order():
 x,R,T,rv,w=sample();prior=np.zeros(3);trace=[];one=a.fit(x,R,T,rv,w,prior,17,1);six=a.fit(x,R,T,rv,w,prior,17,6,trace)
 assert len(trace)>=2 and len(trace)<=6;assert all(r['change']<=r['bound']<0 for r in trace)
 assert objective(x,six,R,T,rv,w,prior,17)<=objective(x,one,R,T,rv,w,prior,17)<=objective(x,prior,R,T,rv,w,prior,17)


def test_market_M17_weights_and_cold_start():
 tick=np.array(['A']*2+['B']*4);w=a.market_weights(tick);assert w.sum()==6;assert w[:2].sum()==w[2:].sum()==3
 np.testing.assert_array_equal(a.fit(np.empty((0,3)),[],[],[],[],np.array([.1,.2,.3]),22,6),[.1,.2,.3]);assert a.market_weights(np.array([])).size==0
 x=np.zeros((4,3));prior=np.array([.3,.2,.1]);np.testing.assert_array_equal(a.fit(x,np.ones(4),np.zeros(4),np.ones(4),np.ones(4),prior,17,6),prior)


def test_quarter_frozen_coefficients_and_strict_maturity_future_mutation():
 dates=pd.to_datetime(['2018-01-02','2018-02-01','2018-03-01','2018-04-01','2018-04-02','2018-05-01','2018-06-30','2018-07-01']);p=pd.DataFrame(dict(ticker=['A']*8,date=dates,tp=dates+pd.Timedelta(days=1),rv=np.linspace(.5,4,8),C=1.,M=1.,w=.5,f_harj=1.,L=1.,D=.2));p.loc[2,'tp']=pd.Timestamp('2018-04-01');x=np.random.default_rng(72).normal(size=(8,3))*.3
 for n in a.RULES:
  B,beta=a.regression(p,x,n,22);np.testing.assert_array_equal(beta[:3],0.);np.testing.assert_array_equal(beta[3:7],np.repeat(beta[3:4],4,axis=0))
  changed=p.copy();cut=pd.Timestamp('2018-04-01');changed.loc[changed.tp>=cut,'rv']=1e10
  _,b2=a.regression(changed,x,n,22);np.testing.assert_array_equal(beta[:7],b2[:7]);assert np.any(beta[3]!=0)


def test_model_loss_prevents_false_armijo_decision_from_rounded_F():
 x=np.array([[1.,0.,0.]]);R=np.array([1.]);T=np.array([0.]);rv=np.array([2.]);w=np.ones(1);b=np.zeros(3);newb=np.array([1e-16,0.,0.]);prior=b.copy()
 F=a.prediction(x,b,R,T)[0];Fn=a.prediction(x,newb,R,T)[0];np.testing.assert_array_equal(F,Fn)
 rounded=a.loss_change(F,Fn,rv,w,b,newb,prior,17);exact=a.loss_change_model(x,R,T,rv,w,b,newb,prior,17)
 assert rounded>0 and exact<0
 with localcontext() as ctx:
  ctx.prec=60;d=Decimal.from_float(1e-16);expected=Decimal(2)*((-d).exp()-1)+d+Decimal(17)*d*d/2
  assert abs(exact-expected)<Decimal('1e-58')
 accepted,value=a.accepted_change(F,Fn,rv,w,b,newb,prior,17,-2e-17,model=(x,R,T));assert accepted and value<0
