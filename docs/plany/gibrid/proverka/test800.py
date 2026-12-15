from core800 import *
import unittest
class Test(unittest.TestCase):
 def test_side(self):
  z=np.zeros((4,44),dtype='<i8');z[:,:22]=50
  z[0,22:]=np.arange(22);z[1,22:]=[0]*9+[1]*4+[-1]*3+[0]*6
  z[2,22:]=[1,-1]*11;z[3,22:]=np.arange(22)%5-2
  for h in H:
   a,_=features(z,h);z[:,22:]*=-1;b,_=features(z,h)
   np.testing.assert_allclose(a[:,46:50],b[:,46:50],atol=1.e-15)
   np.testing.assert_allclose(a[:,50:],-b[:,50:],atol=1.e-15)
   np.testing.assert_allclose(a[:,17:44:3].sum(1),1)
   self.assertTrue(abs(a[0,50])<1e-14)
 def test_rank(self):
  x=np.ones((50,52))
  q,r,*_=check(x,x)
  self.assertFalse(q['ok']);self.assertTrue(all(v['rank']==1 for v in r))
  self.assertEqual(order(np.array([1.,1.e-8,1.e-14])),2)
  with self.assertRaises(ArithmeticError):order(np.array([1.,1.e-10]))
  self.assertEqual(check(x[:0],x)[0]['n'],0)
 def test_bounds(self):
  u=np.ones((100,6));u[:,::2]=-1
  np.testing.assert_equal(roots(u,np.full(100,30.)),u[0]*(-.5))
  B=3.;xp=2.;y=5.;d=.1
  self.assertAlmostEqual((np.log1p(B*d)-y*d)-(np.log1p(xp*d)-y*d),np.log1p(B*d)-np.log1p(xp*d))
  self.assertEqual(base(np.arange(1.,25))[0],13.5)
  a=np.arange(1.,25);a[-1]=np.nan
  self.assertEqual(base(a)[0],12.)
if __name__=='__main__':unittest.main()
