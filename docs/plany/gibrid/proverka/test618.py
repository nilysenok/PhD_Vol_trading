from core618 import *
from test616 import Ordered,Marginals
import unittest
from copy import deepcopy
class Online(unittest.TestCase):
 def setUp(self):
  self.days=np.datetime64('2015-01-01')+np.arange(100)
  rng=np.random.default_rng(42)
  self.X=np.exp(rng.normal(size=(100,17))*.15)
  self.Y=np.exp(rng.normal(size=(100,17))*.9)
  self.B=np.exp(rng.normal(size=(100,17))*.4)
  self.T=np.exp(rng.normal(size=(100,17))*.28)
  self.ax=[(self.days,y) for y in self.Y.T]
 def test_gradient(self):
  p=np.linspace(0.,1.,15);b=-.71;f=np.exp(p*b)
  for y in [0.,1.,.2,17.]:
   r=linear(y,b,f,p)
   np.testing.assert_allclose(r[:,0]*(1-p)+r[:,1]*p,0,atol=1.e-14)
   np.testing.assert_allclose(r,linear(2*y,b,2*f,p))
   def L(t):return y*np.exp(-t*b)+b*t
   np.testing.assert_allclose((L(p-1.e-5)-L(p+1.e-5))/2.e-5,r[:,1]-r[:,0],atol=1.e-8)
   for a in p:self.assertTrue((L(p)-L(a)<=r[:,0]*(1-a)+r[:,1]*a+1.e-14).all())
 def test_missing(self):
  i=NAMES.index('IRAO')
  self.ax[i]=(np.delete(self.days,1),np.delete(self.Y[:,i],1));self.ax[i][1][18]=np.nan
  self.ax[0][1][2]=0.
  for h in H:
   z=Filter(h);n=h+2
   a,w,ends=z.issue(self.ax,self.days[:n],self.B[:n],self.X[:n],self.T[:n])
   self.assertTrue((w[:-1]==.5).all());self.assertEqual(z.n[i],0)
   self.assertEqual(z.n[(i+1)%17],1)
   z.issue(self.ax,self.days[n:],self.B[n:],self.X[n:],self.T[n:])
   self.assertEqual(z.n[i],98-h-int(h<=18));self.assertEqual(z.n[0],99-h)
 def test_zeros(self):
  self.Y[:]=0;S=Filter(1);S.issue(self.ax,self.days[:3],self.B[:3],self.X[:3],self.T[:3])
  np.testing.assert_allclose(S.A[:,0,0],.5*np.log(self.T[0]/self.X[0]))
  S=Filter(1);a,w,_=S.issue(self.ax,self.days,self.B,self.X,self.X)
  self.assertTrue((w==.5).all())
 def test_bounds(self):
  s=Filter(5)
  a,w,_=s.issue(self.ax,self.days[:6],self.B[:6],self.X[:6],self.T[:6])
  self.assertFalse(s.n.any())
  s.issue(self.ax,self.days[6:7],self.B[6:7],self.X[6:7],self.T[6:7]*2)
  np.testing.assert_allclose(s.A[:,0,0],-.5*(self.Y[5]/a[0,:,5]-1)*np.log(self.T[0]/self.X[0]))
 def test_future(self):
  for h in H:
   a,w,_=Filter(h).issue(self.ax,self.days,self.B,self.X,self.T)
   for n in (1,h+1,h+2,46,99,100):
    for alt in [[(d[:n-1],y[:n-1]) for d,y in self.ax],[(d,np.where(d>=self.days[n-1],777.,y)) for d,y in self.ax]]:
     b,z,_=Filter(h).issue(alt,self.days[:n],self.B[:n],self.X[:n],self.T[:n])
     np.testing.assert_array_equal(b,a[:n]);np.testing.assert_array_equal(z,w[:n])
 def test_pooled(self):
  A=np.zeros((17,4,2));A[0,3]=[3,1];A[1,3]=[0,9]
  n=np.array([4,9]+[0]*15)
  p=margins(A,n)
  self.assertAlmostEqual(p[0,3],.5);self.assertAlmostEqual(p[2,3],10/13)
  self.assertAlmostEqual(margins(A,n*0)[0,3],.25)
 def test_trial(self):
  import score618 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  import pandas as pd
  for h in H:
   model=Filter(h)
   for a,b,tag in [(0,50,'2015Q1'),(50,100,'2016')]:
    days=self.days[a:b];F,w,_=model.issue(self.ax,days,self.B[a:b],self.X[a:b],self.T[a:b])
    for key in 'ORH':
     for ctrl in RULES[:5]+[key+'K',key+'C']+[k+'R' for k in 'ORH' if k!=key]:
      self.assertGreater(np.max(abs(F[:,:,RULES.index(key+'R')]-F[:,:,RULES.index(ctrl)])),1.e-6)
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=self.Y[j,i]) for j,s in enumerate(self.days) if s in days for i in range(17)])
    meta=dict(branch='synthetic',block=tag)
    y=suite.split(meta,days,frame,self.ax,None,F,h)
    suite.score(dict(**meta,h=h),y,F,np.zeros_like(y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
