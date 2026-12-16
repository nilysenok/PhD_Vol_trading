from core809 import *
import unittest
class Signal(unittest.TestCase):
 def test_grid(self):
  z=np.zeros((3,17,55),int);z[:,:,1]=3;z[:,:,2]=50;z[:,:,3]=10**11
  z[:,:,5:]=np.random.default_rng(42).integers(-9,10,(3,17,50))
  b=np.ones((3,17))*1.e-20
  x,o=features(z,b)
  self.assertTrue(o.all())
  q=(z[0,0,5:]**2).sum()
  self.assertAlmostEqual(x[0,0,1],q/(q+1))
  np.testing.assert_allclose(features(z[:1],b[:1])[0],x[:1],rtol=0,atol=0)
  t=z.copy();t[1:]=0
  np.testing.assert_equal(features(t,b)[0][0],x[0])
  r=z.copy();r[:,:,5:]=z[:,:,5:].reshape(3,17,5,10)[:,:,:,::-1].reshape(3,17,50)
  y,_=features(r,b)
  np.testing.assert_allclose(y[:,:,16],-x[:,:,16],atol=1e-14)
  np.testing.assert_allclose(y[:,:,19],x[:,:,19],atol=1e-14)
  r[:,9:,1]=0
  self.assertFalse(features(r,b)[1].any())
  self.assertFalse(features(z*0,b)[1].any())
 def test_fit(self):
  r=np.random.default_rng(8)
  for tag,cols in sets.items():
   a=r.normal(size=(5,50,len(cols)))
   a-=a.mean(1,keepdims=True)
   q=r.lognormal(size=(5,50))
   for mode in modes:
    b,g=fit(a,q,mode)
    self.assertLessEqual(g,1e-11)
  i=np.repeat([0,2],[21,22]);w=r.random((43,21));w[i==2,-1]=0
  ct,ids,v=layout(i,w)
  self.assertEqual(list(ids),[2]);self.assertEqual(v,20)
if __name__=='__main__':unittest.main()
