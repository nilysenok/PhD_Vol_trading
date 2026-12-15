from core794 import *
import unittest
class T(unittest.TestCase):
 def test_donors(self):
  bank={i:(np.array([3,5+i]),np.array([[2.,2.],[1.,1.],[.5,.5]]),reg,None) for i in range(10)}
  o,p=avg(bank,1)
  np.testing.assert_allclose(o,1/(44*W))
  np.testing.assert_allclose(p,2*o)
  bank[1]=np.array([15]),np.array([[20.,1.],[-30.,1.]]),reg*2,None
  np.testing.assert_equal(avg(bank,1),(o,p))
  del bank[1]
  np.testing.assert_equal(avg(bank,0),np.zeros((2,2)))
 def test_mix(self):
  a=np.array([[12.,11.],[24.,-4.]])
  u=optimum(a,reg)[0]
  alpha,r=mix(a,reg,u,-u)
  self.assertEqual(alpha,0);np.testing.assert_equal(u,r)
  alpha,r=mix(a,reg,u,.3*u)
  self.assertTrue(0<alpha<1)
  self.assertAlmostEqual(q(r,a+44*W*u,reg*2)-22*dot(u,u*W),q(r,a,reg)-22*dot(r-u,(r-u)*W))
 def test_zero(self):
  rng=np.random.default_rng(16);d=np.arange(128);i=np.arange(22,120)
  z=rng.random((len(i),2));rho=1+z[:,0]*1.e4
  b={0:personal(z,rho,d,i,i+1)}
  m,v,alpha=vectors(b,0,avg(b)[0])
  for j in [5,6]:np.testing.assert_equal(v[j][0],v[1][0])
  self.assertTrue(all(t[-1]<=.25 for t in v))
if __name__=='__main__':unittest.main()
