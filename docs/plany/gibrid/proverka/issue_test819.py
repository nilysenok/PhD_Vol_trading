from release819 import *
import unittest
class Test(unittest.TestCase):
 def test_limit(self):
  a=np.array([[0,1.],[2,1.],[0,2.],[10,10],[1+1e-14,0.]])
  b,n=lifted(a,np.zeros(2),np.array([1.,np.inf]),np.array([1,1,1,0,1],bool),np.array([3.,1.]))
  np.testing.assert_equal(b,[0,3,0,0,3])
  self.assertEqual(n,1)
  self.assertEqual(len(set(rules)),27)
 def test_aggregate(self):
  r=np.random.default_rng(42)
  for n in (1,9,17):
   x=r.normal(size=(n,30,15));x-=x.mean(1,keepdims=True)
   q=r.random((n,30))*5
   b,g=solve(x,q,'G')
   y=np.einsum('ijk,k->ij',x,b[0])
   grad=np.einsum('ijk,ij->k',x,1-q*np.exp(-y))+22*n*b[0]
   self.assertLess(np.linalg.norm(grad)/n,1.e-11)
   np.testing.assert_equal(b,np.tile(b[0],(n,1)))
