"""Synthetic independent K594 verification, before real prefixes."""
import unittest
import numpy as np,pandas as pd
import core591 as c
class Test(unittest.TestCase):
 def sample(self):
  rng=np.random.default_rng(591);B=np.ones((4,17));u=rng.uniform(-.7,.7,(4,17));active=rng.random(B.shape)>.2;Y=rng.uniform(0.,3.,B.shape);Y[0,0]=0.;return B,u,active,Y
 def test_derivatives(self):
  B,u,active,Y=self.sample();rng=np.random.default_rng(2);theta=rng.normal(0,.1,35)
  for method in ('P','M','E'):
   p=c.Problem(B,u,active,Y,method);v,g,H=p.value_grad_hess(theta);self.assertLess(np.max(abs(H-H.T)),1e-12)
   for j in (0,7,17,20,34):
    step=np.zeros(35);step[j]=1e-5
    va,ga,_=p.value_grad_hess(theta+step);vb,gb,_=p.value_grad_hess(theta-step)
    self.assertAlmostEqual(g[j],(va-vb)/2e-5,places=7);np.testing.assert_allclose(H[:,j],(ga-gb)/2e-5,rtol=1e-7,atol=1e-8)
 def test_curvature(self):
  B=np.ones((1,17));act=np.ones_like(B,bool);y=B.copy();v=np.arange(17)-8
  a=c.Problem(B,None,act,y,'P').value_grad_hess(np.zeros(17))[2];b=c.Problem(B,None,act,y,'M').value_grad_hess(np.zeros(17))[2]
  self.assertAlmostEqual(v@a@v,v@b@v,places=11)
 def test_unique(self):
  B,u,O,Y=self.sample()
  for method in ('P','M','E'):
   p=c.Problem(B,u,O,Y,method);theta,n,it=p.solve();self.assertLessEqual(n,1e-9)
   H=p.value_grad_hess(theta)[2];self.assertGreaterEqual(np.linalg.eigvalsh(H).min(),22/17-1e-12)
   if method=='P':self.assertLess(abs(theta[:17].sum()),1e-10)
   self.assertLess(abs(theta[18:].sum()-17*theta[17]),1e-9)
 def test_no_pairs(self):
  B=np.ones((3,17));O=np.zeros_like(B,bool);O[:,0]=True
  for method in ('P','M','E'):
   p=c.Problem(B,np.ones_like(B),O,B,method);x,n,it=p.solve();np.testing.assert_array_equal(x,0.)
 def test_constant(self):
  B=np.ones((2,17));O=np.ones_like(B,bool)
  for method in ('P','M','E'):
   x,n,it=c.Problem(B,None,O,B,method).solve();np.testing.assert_array_equal(x,0.)
 def raw(self,n=35):
  dates=pd.date_range('2014-01-01',periods=n);return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=np.full(n,2.),jump=np.full(n,.5))) for t in c.NAMES],ignore_index=True)
 def test_features(self):
  x=self.raw();s=c.states(x,pd.to_datetime(['2014-02-01']));np.testing.assert_array_equal(s['B'],2);np.testing.assert_array_equal(s['U'][0,:,0],0);np.testing.assert_array_equal(s['U'][0,:,1],1/22);np.testing.assert_array_equal(s['U'][0,:,2],.25);np.testing.assert_array_equal(s['t'],0)
 def test_no_compress_zero(self):
  x=self.raw();x.loc[x.date.eq('2014-01-30'),'rv']=0.;x.loc[x.date.eq('2014-01-30'),'jump']=0.
  s=c.states(x,pd.to_datetime(['2014-02-01']));self.assertFalse(s['active'].any());np.testing.assert_array_equal(s['B'],2)
 def test_missing_own_query(self):
  x=self.raw();s=c.states(x,pd.to_datetime(['2014-02-01']));x=x[~(x.ticker.eq(c.NAMES[0])&x.date.eq('2014-02-01'))];z=c.states(x,pd.to_datetime(['2014-02-01']))
  for field in ('B','active','U','t'):np.testing.assert_array_equal(s[field],z[field])
 def test_future(self):
  x=self.raw();dt=pd.to_datetime(['2014-02-01']);a=c.states(x,dt);y=x[x.date.lt(dt[0])];b=c.states(y,dt)
  z=x.copy();z.loc[z.date.ge(dt[0]),['rv','jump']]*=100
  d=c.states(z,dt)
  for field in ('B','active','U','t'):np.testing.assert_array_equal(a[field],b[field]);np.testing.assert_array_equal(a[field],d[field])
 def test_bad_fallback(self):
  x=self.raw(70);x.date+=c.BAD-pd.Timestamp('2014-02-01');s=c.states(x,pd.to_datetime([c.BAD+pd.Timedelta(days=1)]));i=c.NAMES.index('IRAO');self.assertFalse(s['active'][0,i]);self.assertEqual(s['B'][0,i],2.)
 def test_targets(self):
  x=self.raw();dates=pd.date_range('2014-01-05',periods=3)
  for h in c.H:
   y,tp=c.labels(x,dates,h,cut='2014-02-10');np.testing.assert_array_equal(tp[:,0],dates.to_numpy()+np.timedelta64(h,'D'))
  y,tp=c.labels(x,dates,1,cut='2014-01-07');self.assertTrue(np.isfinite(y[0]).all());self.assertTrue(np.isnan(y[1:]).all())
 def test_issue(self):
  x=self.raw();s=c.states(x,pd.to_datetime(['2014-02-01']));theta=np.r_[np.linspace(-.2,.2,17),.1,np.linspace(.1,-.1,17)]
  F,V=c.issue(s,theta,'A');self.assertAlmostEqual(V.sum(),s['B'].sum(),places=12)
  for y in (0.,1.,10.):
   Z=F.sum()/s['B'].sum();lhs=y/V-y/F+np.log(V/F);rhs=(Z-1)*y/F-np.log(Z);np.testing.assert_allclose(lhs,rhs,rtol=1e-12,atol=1e-12)
 def test_single(self):
  s=c.states(self.raw(),pd.to_datetime(['2014-02-01']));s['active'][:]=False;s['active'][0,0]=True
  F,V=c.issue(s,np.ones(17),'O');np.testing.assert_array_equal(F,s['B']);np.testing.assert_array_equal(V,s['B'])
 def test_zero_label_retained(self):
  B=np.ones((2,17));O=np.ones_like(B,bool);Y=np.zeros_like(B)
  for method in ('P','M','E'):
   p=c.Problem(B,None,O,Y,method);x,g,it=p.solve();self.assertEqual(p.count,34);self.assertEqual(p.pairs,272);self.assertLess(g,1e-9)
   if method=='P':np.testing.assert_array_equal(x,0.)
   else:np.testing.assert_allclose(x,-1/11,rtol=1e-12,atol=1e-14)
 def test_scale_and_missing_personal_day(self):
  raw=self.raw();scaled=raw.copy();scaled[['rv','jump']]*=8;date=pd.to_datetime(['2014-02-01'])
  a=c.states(raw,date);b=c.states(scaled,date);np.testing.assert_array_equal(b['B'],8*a['B']);np.testing.assert_array_equal(a['U'],b['U'])
  shortened=raw[~raw.date.eq('2014-01-08')];y,tp=c.labels(shortened,pd.to_datetime(['2014-01-07']),1);self.assertEqual(tp[0,0],np.datetime64('2014-01-09'))
 def test_quantized_objective_near_minimum(self):
  class Q:
   dim=1;pairs=1;method='rounded quadratic'
   def value_grad_hess(self,beta,hessian=True):
    g=beta-np.array([1.1e-6]);value=1e8+.5*float(g@g)
    if abs(g[0])<5e-7:value=np.nextafter(value,np.inf)
    return value,g,np.eye(1) if hessian else None
  beta,g,it=c.Problem.solve(Q());self.assertLess(g,1e-9);self.assertEqual(beta[0],1.1e-6)
if __name__=='__main__':unittest.main()
