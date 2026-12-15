from core801 import *
import unittest
class Sign(unittest.TestCase):
 def test_equal(self):
  z=np.ones((4,17,4));z[1,:,1:]=1.5
  z[2,::2,1:]=np.nextafter(1.,2.);z[3,0,1:]=1e80;z[3,1,1:]=1e-80
  for h in H:
   m,d,t,_,_=action(z,h)
   self.assertFalse(d[0].any())
   self.assertLess(abs(d[1:3,:,:,0]).max(),1.e-14)
   np.testing.assert_equal(d[:,:,:,0],-d[:,:,:,1])
   self.assertLess(abs(d*m[:,:,None,None]).max(),.5)
   self.assertFalse(any(q['active'] for q in coverage(z,h)))
 def test_rotation(self):
  z=np.exp(np.random.default_rng(42).standard_normal((23,17,4)))
  for h in H:
   p=action(z,h)[1]
   np.testing.assert_allclose(p[:,::-1],action(z[:,::-1],h)[1],rtol=0,atol=2e-15)
   f=z.copy();f[12:]=1
   np.testing.assert_equal(p[:12],action(f,h)[1][:12])
   np.testing.assert_equal(p[:12],action(z[:12],h)[1])
 def test_cancel(self):
  z=np.ones((25,17,4));z[:,1:9,1:]=2;z[:,9:,1:]=.5
  for h in H:
   _,d,t,_,q=action(z,h)
   np.testing.assert_allclose(q[:,:,1],q[:,:,2],atol=1.e-15)
   np.testing.assert_allclose(d[:,:,1],d[:,:,2],atol=1.e-15)
 def test_weights(self):
  z=np.exp(np.random.default_rng(83).normal(size=(30,17,4)))
  y=np.ones((30,17));y[2:,0]=0
  wt=(y>0)/(17*(y>0).sum(0))
  for j,h in enumerate(H):
   _,d,t,*_=action(z,h)
   v=d[:,:,0,0]
   a=[]
   for b in [z[:,:,0],z[:,:,1+j]]:
    p=np.log1p(v*b)-y*v;n=np.log1p(-v*b)+y*v
    np.testing.assert_allclose(p+n,np.log1p(-(v*b)**2),atol=1e-14)
    a.append(((p-n)*wt).sum()/2)
   self.assertAlmostEqual(a[1]-a[0],(t[:,:,0,0]*wt).sum())
   self.assertGreater(abs(a[1]-a[0]),1e-9)
if __name__=='__main__':unittest.main()
