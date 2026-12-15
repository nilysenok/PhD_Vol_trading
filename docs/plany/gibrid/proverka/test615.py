from core615 import *
from test610 import Ordered
import unittest
class Continuation(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_lag(self):
  d=self.d;z=d[d>=self.c][:33];idx=d.searchsorted(z[6])
  self.ax[0][1][idx]=np.nan
  p=signals(self.ax,self.c,z);x,_,pairs,s=features(self.ax,z,p,True)
  self.assertTrue(x[6,0,0,0]);self.assertFalse(x[7,0,0,0])
  self.assertNotIn(z[6],s);self.assertEqual(z[-1],s[-1])
  self.ax[0]=(np.delete(d,idx),np.delete(self.ax[0][1],idx))
  p=signals(self.ax,self.c,z);x,_,pairs,s=features(self.ax,z,p,True)
  self.assertTrue(x[6,0,0,0]);self.assertFalse(x[7,0,0,0])
  self.assertNotIn(z[6],s)
 def test_future(self):
  d=self.d;z=d[d>=self.c][:57]
  p=signals(self.ax,self.c,z);x,_,q,at=features(self.ax,z,p,True)
  self.assertEqual(len(at),len(z)-1)
  for j in (0,1,6,-1):
   s=z[j];days=z[z<=s]
   for ar in [[(d[d<s],y[d<s]) for d,y in self.ax],[(d,np.where(d>=s,999.,y)) for d,y in self.ax]]:
    xp=signals(ar,self.c,days)
    sub,_,_,_=features(ar,days,xp)
    np.testing.assert_array_equal(sub[-1],x[j])
  for m,h in enumerate(H):
   nxt=p[1][2:,:,m]
   np.testing.assert_allclose(q[:-1,:,7,m],np.log(nxt/p[1][1:-1,:,m]),atol=2.e-14)
   np.testing.assert_allclose(q[:-1,:,8:,m],x[1:-1,:,1:,m]-x[2:,:,1:,m],atol=1.e-14)
   a,H0,v,*_=replay(self.ax,self.c)
   ix=d.searchsorted(z[1])-a[0]+1
   self.assertAlmostEqual(q[0,0,0,m],logf(H0[ix,:,0],v[0],h)-logf(H0[ix-1,:,0],v[0],h+1))
 def test_loss(self):
  z=np.sin(np.arange(2*17*14.)).reshape(2,17,14)
  np.testing.assert_allclose(project(z,'M')+project(z,'I'),z,atol=1.e-15)
  b=np.arange(6)/100.
  D=z[:,:,1:7];l=z[:,:,0]
  r=l-np.einsum('tni,i->tn',D,b)
  pred=np.exp(np.einsum('tni,i->tn',D,b))
  np.testing.assert_allclose(np.exp(l)/pred-np.log(np.exp(l)/pred)-1,np.expm1(r)-r,atol=1.e-14)
  for n,m,ok in [(4,12,True),(2,12,False),(4,7,False)]:
   if ok:gate([True]*n)
   else:
    with self.assertRaises(ValueError):gate([True]*min(n,4)+[False]*(4-min(n,4))) if n<4 else gate([True]*m+[False]*(12-m))
 def test_branch(self):
  import score615 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  prior={h:[] for h in H};pairs={h:[] for h in H};d=self.d
  for a,b in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
   c=np.datetime64(a);days=d[(d>=c)&(d<np.datetime64(b))]
   pack=signals(self.ax,c,days);X,_,Q,at=features(self.ax,days,pack,True)
   for i,h in enumerate(H):
    x=X[:,:,:,i];xp=pack[1][:,:,i]
    if pairs[h]:
     beta=train(prior[h],pairs[h],c,{},[])
     short=[tuple(s[:21] for s in pairs[h][0])]
     for rows,p in [(prior[h],short),(prior[h][:21],pairs[h])]:
      self.assertTrue(all(not v.any() for v in train(rows,p,c,{},[]).values()))
     F=forecast(x,xp,pack[2],beta)
    r=archive(self.ax,days,h,x,xp)
    self.assertEqual(support(self.ax,days,h)[1:3],(len(r),len(at)))
    prior[h].extend(r);pairs[h].append((Q[:,:,:,i],at,x[days.searchsorted(at),:,1:]))
    if a.startswith('2014'):continue
    import pandas as pd
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[k],rv=y[j]) for k,(ds,y) in enumerate(self.ax) for j,s in enumerate(ds) if s in days])
    key=dict(branch='synthetic',block='2015Q1' if len(days)>31 else '2015')
    y=suite.split(key,days,frame,self.ax,None,F,h)
    suite.score(dict(**key,h=h),y,F,pack[3],days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
class Penalty(unittest.TestCase):
 def setUp(self):
  self.X=np.cos(np.arange(102)).reshape(1,17,6)
  self.q=np.sin(np.arange(238)).reshape(1,17,14)
  self.b=np.linspace(-.11,.12,6)
 def test_zeros(self):
  for key in ('MR','IR','BR'):
   P,f=penalty(self.q,np.zeros_like(self.X),key)
   self.assertTrue((P==0).all() and (f==0).all())
  x=self.X.copy()
  for a in [-1,0,1,1e-12]:
   x[:,:,2]=a
   v=instruments(x,'BR')
   np.testing.assert_array_equal(v,(0 if abs(a)<=1.e-12 else a)*x[0,:,:3])
 def test_control(self):
  for a in 'IB':
   U=instruments(self.X,a+'R')
   np.testing.assert_array_equal(instruments(self.X,a+'C'),np.roll(U,-1,axis=0))
  np.testing.assert_allclose(np.linalg.norm(instruments(self.X,'MC'),axis=1),1.)
 def test_projection(self):
  z=instruments(self.X,'BR')
  r=np.exp(self.q[0,:,0])
  V=r[:,None]*self.q[0,:,1:7]
  a=r-1
  proj=np.linalg.multi_dot([z,np.linalg.inv(z.T@z+17*np.eye(3)),z.T])/17
  K,f=penalty(self.q,self.X,'BR')
  np.testing.assert_allclose(K,V.T@proj@V,atol=1.e-13)
  np.testing.assert_allclose(f,V.T@proj@a,atol=1.e-13)
  val=diagnostic(self.q,self.X,'B',self.b)
  u=a-V@self.b
  self.assertAlmostEqual(val['linear']**2,u@proj@u)
  self.assertGreater(val['mean'],0.)
 def test_derivative(self):
  for rule in RULES[2:]:
   P,f=penalty(self.q,self.X,rule)
   def cost(beta):return .5*beta@P@beta-f@beta
   grad=P@self.b-f
   self.assertGreaterEqual(np.linalg.eigvalsh(P+22*np.eye(6)).min(),22.-1.e-12)
   for i in range(6):
    eps=np.eye(6)[i]*1.e-4
    self.assertAlmostEqual(grad[i],(cost(self.b+eps)-cost(self.b-eps))/2.e-4,9)
if __name__=='__main__':unittest.main()
