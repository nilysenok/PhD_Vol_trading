from core791 import *
import unittest
class Test(unittest.TestCase):
 def test_hull(self):
  for a,p in [([[0,0]],[0,0]),([[-1,-1],[1,1]],[0,0]),([[-1,-1],[2,0],[0,2]],[0,0]),([[2,2],[2,-1],[4,2]],[2,0]),([[1,1],[2,1]],[1,1])]:
   np.testing.assert_allclose(nearest(np.array(a,float),np.eye(2)),p,atol=1.e-14)
  k=np.diag([44.,176.])
  for a in [None,np.ones(2)]:
   t,q,w=optimum(np.array([[120.,120.]]),k,a)
   self.assertAlmostEqual(w,5.5)
 def test_ledger(self):
  d=np.arange(128);i=np.arange(22,120);v=i+2
  total,t=masks(d,i,v)
  z=np.random.default_rng(42).random((len(i),2))
  rho=1+z[:,0]*3
  m,r=solve(z,rho,d,i,v,dict(Z=0,H=.5,V=.2,M=.2,D=0))
  np.testing.assert_equal(r['V'][1],r['M'][1]);np.testing.assert_equal(r['Z'][1],r['D'][1])
  for k,(_,a,q,g,w) in r.items():
   b=dot(z-m,a);e=np.log1p(b)-rho*b
   true=[e.sum()]+[e[(t!=u).all(1)].sum() for u in np.unique(t)]
   np.testing.assert_allclose(total(e),true,atol=1.e-12)
   self.assertAlmostEqual(g,e.sum() if k.endswith('F') else min(true))
   self.assertGreaterEqual(g+1e-12,q+44*a[0]**2+176*a[1]**2)
  with self.assertRaises(AssertionError):masks(d,i,i)
 def test_prefix(self):
  d=np.arange(34);h=np.tile([1,4,0,0],(34,1));h[24]=0
  s=np.array([24,25,26]);u,x,j=pull(d,h,s)
  self.assertEqual(list(u[:,0]),[1,0,1])
  np.testing.assert_equal(center(x,u[:,0]>0,np.ones(2)),[[-1,-1],[0,0],[-1,-1]])
  for day,val in zip(s,u):
   np.testing.assert_equal(pull(d[:day],h[:day],np.array([day]))[0][0],val)
   r=h.copy();r[day:]=99
   np.testing.assert_equal(pull(d,r,np.array([day]))[0][0],val)
if __name__=='__main__':unittest.main()
