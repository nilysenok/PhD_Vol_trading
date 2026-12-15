from core798 import *
import unittest
class Sign(unittest.TestCase):
 def test_levels(self):
  self.assertEqual(exact([F(2)]*22),(3**21-1,21,21))
  self.assertEqual(exact([F(1,2)]*22),(0,21,-21))
  self.assertEqual(exact([F(1)]*22),((3**21-1)//2,0,0))
  self.assertEqual(exact([F(2)]*21+[F(1,2)])[0]//3**19%3,1)
  a=[F(2)]*21+[F(1,2)]
  self.assertNotEqual(exact(a)[1],exact(a[::-1])[1])
 def test_time(self):
  d=np.datetime64('2015-01-01')+np.arange(75);s=d[22:]
  t=(d[:,None]+np.array([600,1100],dtype='timedelta64[m]')).ravel()
  p=np.arange(1.,151.);a=close(d,t,p)
  z,_=single(d,a,s)
  self.assertFalse(z[:20,2].any());self.assertTrue(z[20:,2].all())
  np.testing.assert_equal(z,single(d,a*4,s)[0])
  q=a.copy();q[50,0]=0
  h,_=single(d,q,s)
  self.assertFalse(h[29,0]);self.assertEqual(h[29,1],1)
  np.testing.assert_equal(z[:29],h[:29])
  np.testing.assert_equal(z[:29],single(d[:50],a[:50],s[:29])[0])
  self.assertFalse(single(d,np.ones_like(a),s)[0][:,3:].any())
 def test_peer(self):
  d=np.arange(25).astype('datetime64[D]');t=d[-1:]
  a=np.tile([1.,2.],(25,1));rows=[(d,a)]*15+[(d,a[:,::-1]),(d[:-2],a[:-2])]
  u=panel(t,rows)
  np.testing.assert_equal(u[0,0,-3:],[15,14,1]);np.testing.assert_equal(u[0,-1,-3:],0)
if __name__=='__main__':unittest.main()
