from core795 import *
from itertools import product
import unittest,pandas as pd
class T(unittest.TestCase):
 def test_equal(self):
  b=np.ones((1,17,22),int);b[:,:,:11]=-1
  live=np.ones((1,17),bool)
  z=metrics(b,live);b[0,2]*=-1
  u=metrics(b,live)
  self.assertEqual(z[0,0,4],u[0,0,4]);self.assertNotEqual(z[0,0,6],u[0,0,6])
  g=metrics(b[:,:,::-1],live)
  np.testing.assert_equal(g[0,:,:10],u[0,:,:10]*np.array([1,1,-1,1,1,1,1,-1,1,1]))
  row=22*b[0,1:]-b[0,1:].sum(1)[:,None]
  resid=row*W-(row*w).sum(1)[:,None]*w
  c=sum((a*d).sum() for i,a in enumerate(resid) for j,d in enumerate(resid) if i!=j)
  self.assertEqual(c,u[0,0,9]*W)
  x=y=0
  for i,j in product(range(22),repeat=2):
   a=np.roll(row[0],i);d=np.roll(row[1],j)
   x+=sum(a*d);y+=sum(a*w)*sum(d*w)
  self.assertEqual((x,y),(0,0))
 def test_masks(self):
  ds=np.arange(80);u=np.random.default_rng(72).integers(0,12,(80,17))
  u[:23,1]=-1;s=np.array([20,23,54]);z=make(ds,u,s)
  self.assertFalse(z[0].any())
  self.assertEqual(z[1,1,0],0);self.assertEqual(z[1,1,3],16)
  for i in range(17):
   for j in [-1,0,35]:
    a=u.copy();a[:,i]=j
    np.testing.assert_equal(make(ds,a,s)[:,i,3:],z[:,i,3:])
  for i,t in enumerate(s):
   a=u.copy();a[t:]=-1
   np.testing.assert_equal(make(ds,a,s)[i],z[i])
   np.testing.assert_equal(make(ds[:t],u[:t],s)[i],z[i])
  a=u.copy();a[:,:10]=-1
  cold=make(ds,a,s);self.assertFalse(cold[:,:,4:].any())
  t=make(ds,np.zeros_like(u),s)[-1]
  self.assertTrue(t[:,0].all());self.assertFalse(t[:,1:3].any())
  np.testing.assert_equal(make(ds,u[:,::-1],s)[:,:,3],z[:,::-1,3])
 def test_defect(self):
  df=pd.DataFrame(dict(date=np.repeat(BAD,17),ticker=NAMES,rv=0.))
  d,a=calendar(df)
  self.assertEqual(a[0,NAMES.index('IRAO')],-1);self.assertEqual(a.sum(),-1)
if __name__=='__main__':unittest.main()
