from core814 import *
from core813 import entry
from test813 import grid
import unittest
class Checks(unittest.TestCase):
 def test_coverage(self):
  d=BAD+np.arange(1,21);z=np.ones((20,51,2),dtype=np.int64)
  for k in range(5):z[k,(np.arange(27)+k)%51]=-1
  self.assertEqual(entry(d,z,20)[1],1)
  self.assertEqual(rec(d,z,20)[1],2)
  z[0,50]=-1
  self.assertEqual(rec(d,z,20)[1],1)
  self.assertEqual(rec(d-1,z,20)[1],0)
  self.assertEqual(rec(d,z,19)[1],0)
 def test_subset(self):
  a=np.array([[1,-1,0,1,1,1],[-1,-1,-1,-1,-1,-1],[0,1,0,-1,-1,-1]])
  self.assertEqual(classify('X',a),dict(Xplus=1,Xminus=1,XstableP=0,XstableM=1,Xflip=1,Xlost=1))
 def test_weights(self):
  z=np.array([9,0,1]);r=z[::-1]
  self.assertEqual(temporal(z,r,z*0,r*0),[2,0,0,0,0,5,0])
  self.assertEqual(temporal(z,r,np.array([9,0,-1]),np.array([1,0,-9])),[2,1,0,1,0,5,0])
  self.assertEqual(temporal(z,r,np.array([9,0,-1]),np.array([1,0,0])),[2,1,-1,1,1,4,0])
  self.assertEqual(temporal(z,r*0,z,r*0),[0]*7)
  self.assertEqual(temporal(z,z-r.clip(max=1),z*0,z-r.clip(max=1)),[1,-1,-1,0,0,1,0])
 def test_physical(self):
  rng=np.random.default_rng(814);a=rng.integers(1,100,size=(2,20));b=a*(rng.integers(0,3,size=(2,20))-1)
  output=temporal(*a,*b)
  for i in range(20):
   sign_d=temporal(*np.delete(a,i,1),*np.delete(b,i,1))[2]
   self.assertTrue(output[5+sign_d]&(1<<i))
 def test_cut(self):
  d,t,a=grid()
  def f(d0,t0,x):return matrix(d,[bars(d0,t0,x)])
  result=f(d,t,a);a[51*21:]=0
  np.testing.assert_equal(result,f(d,t,a))
  np.testing.assert_equal(result,f(d[:21],t[:51*21],a[:51*21]))
  old=bars(d,t,a)[1]
  for k in range(5):
   z=old[:20].reshape(4,5,51,2)
   p,q=np.delete(z,k,1).sum((1,2)).T.tolist()
   test=geom(ranks(p),ranks(q))
   self.assertEqual(result[20,0,18+k],sign(test[5]))
   self.assertEqual(result[20,0,24+k],sign(test[7]))
