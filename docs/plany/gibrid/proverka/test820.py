from core820 import *
import unittest
class Test(unittest.TestCase):
 def test_center(self):
  z=np.random.default_rng(42).normal(size=(12,5,16));sig=np.tile([-1]*8+[1]*8,(12,1))
  a,c,l=project(z,sig);b,_,_=project(z[:,::-1],sig)
  np.testing.assert_allclose(a,b*[1,1,-1],atol=1e-14)
  np.testing.assert_equal(a,project(z,-sig)[0])
  for x in [np.repeat(z[:,:,:1],16,2),z*(np.arange(16)==3)]:np.testing.assert_allclose(project(x,sig)[0],0.,atol=1.e-14)
 def test_early(self):
  d=BAD+np.arange(1,53)
  y=np.random.default_rng(23).random((17,len(d)))
  f=matrix25(d[32:36],list(zip([d]*17,y)))
  y[:,36:]=50.
  for days,q in [(d,y),(d[:36],y[:,:36])]:
   t=matrix25(d[32:36],list(zip([days]*17,q)))
   for a,b in zip(f,t):np.testing.assert_equal(a,b)
 def test_sign(self):
  x=np.random.default_rng(12).uniform(-1,1,(50,25))
  y=1+x[:,19,None]*np.array([.5,-.5,0.])
  x[:,21]=x[:,1]
  d,s,f,c=orient(x,y,x,np.ones(50,bool))
  np.testing.assert_equal(d,[1,0,1]);np.testing.assert_equal(s[:,0],[1,-1,0])
  self.assertFalse(c.any())
  for r in orient(x[:21],y[:21],x,np.ones(50,bool)):self.assertFalse(r.any())
 def test_algebra(self):
  t=np.arange(1.,13.)
  for u in [t,t[::-1]]:
   terms(t,t*2,t,u,t*.1,-t)
  self.assertEqual(daily(np.array([1,1,2]),np.array([1.,2.,-1.])),(3.,-1.))
