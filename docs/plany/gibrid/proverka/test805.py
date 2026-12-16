from core805 import *
from core804 import moment
import unittest
class Shape(unittest.TestCase):
 def test_equal(self):
  for z in (np.arange(1.,90),np.ones(100),np.ones(0),np.array([.25,.25,2.1])):
   r=vector(z);p=moment(z)[0]
   for k in r:self.assertAlmostEqual(r[k],p[k])
 def test_transfer(self):
  v=np.random.default_rng(42).lognormal(size=(52,17))
  v[:4,0]=np.nan
  p=[vector(z[np.isfinite(z)]) for z in v.T]
  m=fit(p,v,True);self.assertEqual(m.shape,(17,6))
  self.assertTrue((fit([],None,False)==1).all())
  d=donors(v[5:].T);v[5:,5]*=10;np.testing.assert_equal(d[5],donors(v[5:].T)[5])
 def test_constant(self):
  v=np.ones((38,17))
  np.testing.assert_equal(fit([vector(z) for z in v.T],v,True),1.)
  v[:,0]=2
  m=fit([vector(z) for z in v.T],v,True)
  self.assertTrue(m[0,0]<2)
  self.assertAlmostEqual(m[0,1],2);self.assertAlmostEqual(m[0,2],2)
  self.assertGreater(vector(v.ravel())['plus'],0)
if __name__=='__main__':unittest.main()
