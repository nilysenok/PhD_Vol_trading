from core808 import *
from core807 import keys as orig
import unittest
class Shape(unittest.TestCase):
 def test_keys(self):
  r=np.arange(100).reshape(2,50);a=keys(r)
  np.testing.assert_equal(a[:,:,0],orig(r));np.testing.assert_equal(a[:,:,1],orig(r))
  r[1,:43]=NA;u=keys(r)
  self.assertTrue((u[1,43:,0]<u[1,43:,1]).all())
  d=np.datetime64('2014-03-01')+np.arange(30)
  t=(d[:,None]+np.arange(600,631,10).astype('timedelta64[m]')).ravel()
  p=np.tile([1.,2.,3.,5.],30);keep=(np.arange(len(t))%4!=2)
  p=p[keep];t=t[keep]
  z=query(d,d,grid(d,t,p))
  self.assertTrue((z[1:,2]==1).all());self.assertEqual(z[22,1],2);self.assertEqual(z[23,1],3)
  u=metrics(np.repeat(z[:,None,:],17,axis=1))
  self.assertFalse(u.any(axis=(0,1))[1]);self.assertFalse(u[:,:,9].any())
  for i in [3,22,23,29]:
   k=t<d[i];q=p.copy();q[~k]=10
   np.testing.assert_equal(z[i],query(d,d,grid(d,t,q))[i])
   np.testing.assert_equal(z[i],query(d[[i]],d[:i],grid(d[:i],t[k],p[k]))[0])
 def test_triple(self):
  z=np.zeros((1,17,55),dtype=np.int64);z[:,:,1]=3;z[:,:,3:5]=200000000000
  z[:,:,5:]=NA;z[:,:,5:10]=[3,-1,1,-1,-1]
  v=metrics(z)
  self.assertEqual(v[0,0,5],0.)
  self.assertNotEqual(v[0,0,6],0.)
  z[:,:,7]=NA
  self.assertEqual(metrics(z)[0,0,9],0.)
 def test_shift(self):
  z=np.zeros((1,17,55),int);z[:,:,1]=3;z[:,:,3:5]=200000000000
  z[:,:,5:]=NA;z[:,10:,1]=0;z[:,0,5]=-2;z[:,0,9]=1;z[:,1:10,5:15]=1;z[:,1:10,5]=-3
  v=metrics(z)
  self.assertEqual(v[0,0,12],1);self.assertEqual(v[0,1,12],0)
  self.assertGreater(v[0,0,7],0)
  self.assertAlmostEqual(v[0,0,8],-v[0,0,7])
  z[:,1,14]=NA;self.assertFalse(metrics(z)[:,:,12].any())
if __name__=='__main__':unittest.main()
