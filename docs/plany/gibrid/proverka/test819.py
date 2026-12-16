from core819 import *
from itertools import combinations
import unittest
class Test(unittest.TestCase):
 def test_center(self):
  sig=np.full((12870,16),-1)
  for q,k in enumerate(combinations(range(16),8)):sig[q,list(k)]=1
  np.testing.assert_equal(np.einsum('ij,ik->jk',sig,sig)*15,12870*(16*np.eye(16)-1))
  z=np.random.default_rng(1).uniform(-1,1,(5,16))
  arr=design(np.tile(z,(len(sig),1,1)),sig,-sig,(np.ones(len(sig)),np.ones(len(sig))))
  np.testing.assert_allclose(arr[:,13:].mean(0),0,atol=1.e-15)
  np.testing.assert_equal(arr[:,13::2],arr[:,14::2]*[1,-1,1])
  z[:,:15]=0
  a=design(z[None],sig[:1],sig[-1:],([0],[0]))
  np.testing.assert_allclose(a[:,13:],0,atol=1.e-16)
 def test_windows(self):
  d=BAD+np.arange(-23,9);s=d[27:];axes=[(d,np.ones(len(d))) for j in range(17)]
  f,m=window(s,axes,3)
  self.assertEqual(list(m[0,27:]),[65280,61455,1])
  self.assertEqual(f[0,12],0)
  self.assertEqual(window(s,axes,1)[1][0,0],-1)
  axes[3][1][25:]=np.nan
  for x,y in zip((f,m),window(s,axes,3)):np.testing.assert_equal(x,y)
  self.assertEqual(window(s,axes,1)[1][-1,0],-1)
  axes[2][1][23:27]=10000
  axes[4][1][25]=0
  x,y=window(s,axes,3)
  self.assertTrue(x[1,12]>0)
  for k in range(len(s)):
   trimmed=[(days[days<s[k]],q[days<s[k]]) for days,q in axes]
   a,b=window(s[[k]],trimmed,3)
   np.testing.assert_equal(y[[k]],b);np.testing.assert_equal(x[[k]],a)
 def test_norm(self):
  z=np.random.default_rng(8).normal(size=(42,19))
  z[:,1]=1.
  a,c,s=normalize(z);self.assertEqual(s[1],np.inf)
  self.assertEqual(abs(a).max(),1.)
  np.testing.assert_allclose(normalize(7*z+5)[0],a,atol=1.e-14)
  v=np.tile(a[None],(9,1,1));rho=np.ones((9,42));rho[:,0]=30
  b,g=solve(v,rho,'G')
  np.testing.assert_allclose(b,solve(v,rho,'J')[0],atol=1.e-12)
  self.assertLessEqual(g,1e-11)
  self.assertEqual(assess(np.repeat(np.arange(9),42),v.reshape(-1,19))[2],16)
