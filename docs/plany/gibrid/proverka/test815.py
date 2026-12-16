from core815 import *
from itertools import permutations
import unittest
class Checks(unittest.TestCase):
 def test_limit(self):
  b=np.ones(5);x=np.array([.6,1.,1.+2e-15,1.-1.e-14,4.])
  h=hinge(b,x)
  np.testing.assert_allclose(h,hinge(x,b),rtol=1.e-14)
  np.testing.assert_allclose(h*8,hinge(b*8,x*8),rtol=1.e-14)
  self.assertEqual(h[1],1.)
  self.assertTrue(((h-b)*(x-h)>=0).all())
  np.testing.assert_equal(np.sign((h*1.1-h)*(x-b)),np.sign(x-b))
 def test_fixed(self):
  for r in [[1,2,2,4,3],[2,1,1,4],[1,2,3,4,5]]:
   y=np.asarray([r],float)
   j,p=five(y,np.ones((1,1)))
   self.assertTrue(j[0]>0);z=norm(y[0],1.)
   def score(t):return sum(u*v for u,v in zip(t,t[1:]))
   ref=[score((z[0],*q,z[-1])) for q in permutations(z[1:-1])]
   self.assertAlmostEqual((score(z)-np.mean(ref))/8,p[0])
   np.testing.assert_allclose(five(y[:,::-1],np.ones((1,1)))[1],p,atol=1e-14)
 def test_coverage(self):
  d=np.tile(np.arange(20),(1,17,1))
  y=np.ones(d.shape);b=np.ones(d.shape[:2]);x=b.copy()
  y[:,10:]=0;y[0,0,-5:]=[.5,.5,1,1.5,1.5]
  z=matrix(d,y,b,x)
  self.assertEqual(z[0,0,1:6].tolist(),[2,9,0,0,1])
  self.assertEqual(z[0,0,11],1)
  d[0,9,0]=99
  z=matrix(d,y,b,x);self.assertEqual(z[0,0,1:3].tolist(),[1,8])
  self.assertFalse(z[0,0,11:].any())
  d[:,3,0]=int(BAD.astype(int))
  self.assertEqual(matrix(d,y,b,x)[0,3,1],0)
 def test_clock(self):
  d=BAD+np.arange(1,31);s=d[20:23];y=np.random.default_rng(815).random((17,len(d)))
  def calc(a,b):return matrix(*history20(s,list(zip([a]*17,b))),np.ones((3,17)),np.full((3,17),1.2))
  z=calc(d,y);y[:,22:]=0
  np.testing.assert_equal(z,calc(d,y))
  np.testing.assert_equal(z,calc(d[:22],y[:,:22]))
