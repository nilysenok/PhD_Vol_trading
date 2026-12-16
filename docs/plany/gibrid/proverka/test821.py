import unittest
from core821 import *
class Test(unittest.TestCase):
 def test_bound(self):
  gen=np.random.default_rng(108)
  n=10;m=40;ds=np.tile(np.arange(m),n);i=np.repeat(np.arange(n),m)
  x=gen.uniform(-1,1,(n*m,3));r=np.exp(gen.normal(size=len(i)))
  for v in [ds+1,ds+5,ds+22]:
   count,h,d,b=estimate(ds,v,i,x,r,np.arange(17)<n)
   np.testing.assert_equal(count[:n],m)
   for k in range(n):
    for q,name in enumerate(methods):bound(x[i==k],r[i==k],h[k],d[k],b[k,q],name)
  x[:]=0
  self.assertFalse(estimate(ds,v,i,x,r,np.arange(17)<n)[3].any())
 def test_protect(self):
  g=np.array([[4,0,2],[-1,0,2],[1,0,0.]])
  np.testing.assert_equal(protected(g,[1,1,2]),[1,0,0])
  np.testing.assert_equal(protected(g,[1,2,3]),[0,0,2])
 def test_transfer(self):
  ds=np.arange(10)*0;v=ds+22;r=ds+2.
  for u in [v,ds]:
   u[0]+=1
   np.testing.assert_equal(others(ds,v,r)[0],1.)
   u[0]-=1
   np.testing.assert_equal(others(ds,v,r)[0],2.)
  r[0]=.1
  ct,h,d,b=estimate(ds,v,np.arange(10),np.ones((10,3)),r,np.arange(17)<10)
  self.assertGreater(bound(np.ones((1,3)),r[:1],h[0],d[0],b[0,3],'M')[0],0.)
  self.assertFalse(b[:,2].any())
