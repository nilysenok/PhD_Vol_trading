from core806 import *
import unittest
class Shape(unittest.TestCase):
 def test_center(self):
  z=np.array([.5,1.5]);self.assertAlmostEqual(center(z),.875)
  self.assertAlmostEqual(center(z*2),5/3)
  a=np.array([.875,5/3,1e14])
  np.testing.assert_allclose(roots(z*2,a[:2]),[.5,1])
  np.testing.assert_allclose(roots(np.full(2,1.25),a),a/1.25)
  self.assertAlmostEqual(center(z*1e14)/1.e14,.75)
  with self.assertRaises(AssertionError):roots(z*0,a)
  with self.assertRaises(AssertionError):roots(z,a*0)
 def test_shape(self):
  v=np.tile([.5,1.5],(17,17)).T*np.arange(1,18)
  a=network(v,True);m=fit(a,v,True)
  np.testing.assert_allclose(a[0,:,1],1./np.arange(1,18))
  np.testing.assert_allclose(a[0,:,2:4].sum(1),.125)
  np.testing.assert_allclose(m[:,0],m[:,3])
  self.assertFalse(network(v,False).any());np.testing.assert_equal(fit(None,None,False),1.)
 def test_shift(self):
  v=np.exp(np.random.default_rng(42).standard_normal((35,17)))
  v[1:4,0]=np.nan;v[4,1]=np.nan
  z=v.copy();z[:,2]=np.roll(v[:,2],5)
  a=network(v,True);b=network(z,True)
  m=fit(a,v,True);t=fit(b,z,True)
  np.testing.assert_allclose(m[:,[0,1,3,4,5,6]],t[:,[0,1,3,4,5,6]])
  self.assertGreater(abs(m[:,2]-t[:,2]).max(),1.e-6)
  self.assertEqual(a[0,1,0],31)
  t=v.copy();t[np.isfinite(v[:,1]),1]=np.roll(v[np.isfinite(v[:,1]),1],1)
  self.assertAlmostEqual(network(t,True)[0,1,4],a[0,1,5])
  a[np.arange(17),np.arange(17),4:]=100
  np.testing.assert_equal(fit(a,v,True),m)
if __name__=='__main__':unittest.main()
