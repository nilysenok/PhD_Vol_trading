import unittest
from core824 import *
class Test(unittest.TestCase):
 def test_equal(self):
  r=np.arange(1.,18.)
  b=np.sin(r)/3
  self.assertAlmostEqual(cost(r,b),cost(r*7,b+.1))
  def prof(v):
   w=v/v.mean()
   return np.sum(w-1-np.log(w))
  self.assertAlmostEqual(cost(r,b),prof(r*np.exp(-b))-prof(r))
  self.assertAlmostEqual(cost(r,np.full(17,.2)),0.)
 def test_groups(self):
  x=np.ones((17,3));idx=np.arange(17);t=np.ones(17);a=t>0
  g,q,c=grouping(t,idx,t,x,a)
  self.assertEqual(len(g),1);self.assertFalse(c.any())
  self.assertFalse(train(x,idx,q,g,a)[1].any())
  t[:8]=2
  self.assertFalse(grouping(t,idx,t,x,a)[0])
  r=np.tile(np.r_[1e5,np.ones(16)],600);z=np.ones((len(r),3))*.02
  i=np.tile(idx,600)
  groups,q,c=grouping(np.repeat(np.arange(600),17),i,r,z,a)
  h,b,v,l=train(z,i,q,groups,a)
  self.assertAlmostEqual(sum(abs(b[0])),.5)
  self.assertFalse(transform(z[:0],z,a).any())
 def test_before(self):
  rng=np.random.default_rng(22)
  z=rng.random((55,25));f=rng.random((5,17))+.01
  mask=f>0;mask[0,9:]=False
  x=rng.random((5,17,3));x[1:,0]=0
  b=rng.random((17,2,3))*.1
  q,sel=forecast(f,x,mask,b)
  self.assertFalse(sel[0].any())
  self.assertTrue(sel[1:].all())
  self.assertFalse(np.array_equal(q[2,0],f[2,0]*np.ones(3)))
  np.testing.assert_allclose(q[:,:,2].sum(1),f.sum(1),rtol=1.e-14)
  for k in (0,-1):
   np.testing.assert_equal(forecast(f[[k]],x[[k]],mask[[k]],b)[0],q[[k]])
  y=rng.random((50,25))
  np.testing.assert_equal(transform(z,y,y[:,0]>0)[[-1]],transform(z,y[[-1]],np.ones(1,bool)))
