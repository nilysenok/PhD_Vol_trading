import unittest
from core816 import *
class Checks(unittest.TestCase):
 def test_algebra(self):
  ds=BAD+np.arange(1,41);s=ds[20:35]
  a=np.random.default_rng(42).random((17,len(ds)))
  b=np.ones((len(s),17));x=.9*b
  def calc(a):return features(s,list(zip([ds]*17,a)),b,x)
  r,t=calc(a)
  a[:,35:]=0
  np.testing.assert_equal(calc(a)[0],r)
  a[:,[1,3]]=a[:,[3,1]]
  transformed=calc(a)[0]
  np.testing.assert_allclose(r[0,:,:12],transformed[0,:,:12],atol=1.e-14)
  d=norm(a[:,:5],hinge(b,x)[0,:,None])
  np.testing.assert_allclose(transformed[0,:,12]-r[0,:,12],(d[:,0]-d[:,4])*(d[:,1]-d[:,3])/32,atol=1e-14)
  cold,_=features(ds[:1],list(zip([ds]*17,a)),b[:1],x[:1])
  self.assertFalse(cold.any())
 def test_group(self):
  v=np.tile(np.linspace(-1,1,28),(9,1))[:,:,None]
  q=1.2+v[:,:,0]
  g,err=aggregate(v,q)
  self.assertLess(err,1e-11)
  np.testing.assert_allclose(g,fit(v,q,'J')[0],atol=1e-13)
  self.assertEqual(len(layout(np.arange(17),np.zeros((17,16)))[1]),0)
 def test_ledger(self):
  x=np.array([2.,1.,3.]);b=np.array([1.,2.,3.])
  a=menu(b,x,b);c=menu(b,x,x)
  np.testing.assert_equal(a,b);np.testing.assert_equal(c,x)
  np.testing.assert_equal(menu(b,x,hinge(b,x)),x)
  y=np.array([3.,.5,2.])
  def diff(a,c):return y*(1/a-1/c)+np.log(a/c)
  left=np.where([1,0,1],a,c);right=np.where([1,0,1],c,a)
  self.assertAlmostEqual(sum(diff(left,right)),diff(a,c)[0]+diff(c,a)[1])
  old=capture(y,x,{k:x for k in parents.values()})
  x[:]=0
  self.assertTrue((old>0).all())
