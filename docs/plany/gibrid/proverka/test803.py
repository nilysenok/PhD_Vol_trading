from core803 import *
import unittest
class Test(unittest.TestCase):
 def test_weights(self):
  self.assertEqual(smooth(np.array([1.,4.])),1+3/(23+2**(-1/22)))
  z=np.ones((23,17));z[:,1:]=np.nan
  z[0,1]=3;z[1,2:]=5;z[2:,2]=1;z[0,0]=4.
  self.assertEqual(stats(z,0)['ready'],1)
  a=fit(z,0)
  self.assertAlmostEqual(a[0],1+3/45)
  self.assertAlmostEqual(a[4],1+6/45)
  self.assertAlmostEqual(a[2]-a[5],(1+15*3)/(45*16))
  z[:,0]=2;self.assertEqual(fit(z,0)[0],fit(z,0)[2])
  z[1]=np.nan;self.assertFalse(stats(z,0)['ready'])
 def test_clock(self):
  d=np.datetime64('2015-03-01')+np.arange(30)
  hist=[(d[:2],np.array([0,2]),d[[5,5]],np.array([3.,4.]))]
  self.assertEqual(table(hist,d[6])[1].shape,(1,17))
  with self.assertRaises(AssertionError):table(hist,d[5])
 def test_policy(self):
  b=np.ones(5);x=np.array([1.,1.,1.,4.,.25])
  d,c=shifts(b,x,np.array([1.,2.,.5,50.,.05,1.]),True)
  np.testing.assert_equal(d[:,0,0],0)
  np.testing.assert_equal(d[0,3,:],-.5);np.testing.assert_equal(d[1,4,:],.5)
  np.testing.assert_equal(c[:,:3].sum(1),5)
  self.assertEqual(c[0,3],0)
  self.assertEqual(c[3,3],1)
  self.assertEqual(d[3,3,2],0.)
  self.assertFalse(any(np.any(z) for z in shifts(b,x,np.ones(6),False)))
if __name__=='__main__':unittest.main()
