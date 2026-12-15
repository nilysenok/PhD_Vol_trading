from core596 import *
from test592 import Check
import unittest
class Revision(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2014-10-25',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_transition(self):
  st=np.array([[.4],[.3],[.2],[.02],[.3]])
  v=np.array([.5])
  after=step(st,np.array([.03]),v,np.array([np.nan]))
  self.assertAlmostEqual(logf(st,v,23)[0],logf(after,v,22)[0])
  self.assertNotEqual(logf(st,v,23)[0],logf(after,v,23)[0])
  self.assertAlmostEqual((st[0]+st[2]/2)[0],(after[0]+after[2]/2)[0])
  high=step(st,np.array([.03]),v,np.array([10.]))
  self.assertGreater(logf(high,v,1)[0],logf(st,v,2)[0])
 def test_even_odd(self):
  a=np.array([1.,4.,5.,8.])
  ar=np.column_stack((a+1,-np.ones(4),a))
  np.testing.assert_array_equal(median_stats(ar),[5.5,-1,2,4.5])
  np.testing.assert_array_equal(median_stats(ar[:3]),[5,-1,1,4])
 def test_masks(self):
  A=np.zeros((2,17,3))
  A[0,1:3]=np.nan;A[1,3:5]=np.nan
  ok,bits=peers(A,7)
  self.assertEqual(ok.sum(),12);self.assertEqual(bits,2**17-1-30-128)
  self.assertFalse(ok[7])
  A[1,8]=np.nan;self.assertEqual(peers(A,7)[0].sum(),11)
 def test_eligibility(self):
  d=self.d;z=d.searchsorted(self.c)
  def sparse(m):
   return [(np.delete(d,z-1),np.delete(y,z-1)) if i<m else (d,y) for i,(_,y) in enumerate(self.ax)]
  A=signals(sparse(4),self.c,d[z:z+1])
  B=signals(sparse(5),self.c,d[z:z+1])
  self.assertTrue(np.isfinite(A[0][0,6]).all());self.assertTrue(np.isnan(B[0][0,6]).all())
 def test_before_query(self):
  d=self.d;dates=d[d>=self.c]
  a=signals(self.ax,self.c,dates)
  for j in [0,-1]:
   at=dates[j]
   cut=[(s[s<at],y[s<at]) for s,y in self.ax]
   alt=[(s,np.where(s>=at,1e3,y)) for s,y in self.ax]
   for A in [cut,alt]:
    b=signals(A,self.c,dates[[j]])
    for p,q in zip(a[:-1],b[:-1]):np.testing.assert_array_equal(p[j],q[0])
 def test_missing_and_horizon(self):
  d=self.d;dates=d[d>=self.c]
  self.ax[0][1][-24]=np.nan
  out=signals(self.ax,self.c,dates)
  y,t,r=labels(self.ax,dates,out[3][:,:,2],out[-1],22)
  self.assertEqual(t[0,0],dates[22]);self.assertTrue(np.isnan(r[0,0]))
  self.assertTrue(np.isnan(out[0][1:3,0]).all())
  self.assertEqual(np.isfinite(y).sum(),34)
  self.assertTrue(np.isfinite(r[1,0]))
 def test_rank_and_support(self):
  X=np.ones((50,3));X[:,1]=np.arange(50)/49;X[:,2]=X[:,1];y=np.full(50,2.)
  for n in (0,21,22):
   b,rank,grad=solve(X[:n],y[:n]);self.assertEqual(rank,2 if n else 0)
   self.assertEqual(bool(np.all(b==0)),n<22)
   if n==22:self.assertLess(grad,1e-9)
  X[:,2]=X[:,1]**2
  for r in [y,y*0]:
   b,k,g0=solve(X,r);self.assertEqual(k,3)
   self.assertLess(np.linalg.norm(X.T@(1-r*np.exp(-X@b))+22*b),1e-9)
 def test_gains(self):
  y=np.array([4.,1.,.1]);u=np.array([1.,.4,1.]);w=np.array([.2,.7,1.]);r=np.array([1.,np.nan,.5])
  a,b,c,d=gains(w,u,r,y)
  np.testing.assert_allclose(a,b+c+d,atol=1e-14)
  np.testing.assert_allclose(a,y/w-np.log(y/w)-y/u+np.log(y/u),atol=1e-14)
  self.assertGreater(a[0],0)
if __name__=='__main__':unittest.main()
