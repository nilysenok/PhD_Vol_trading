import unittest
from scipy.integrate import quad
from core592 import *
import pandas as pd

class Check(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  self.y=1e-4*np.exp(np.sin(np.arange(len(self.d))/7))
 def test_nnls(self):
  for p in ([1.,2.,3.],[0,2,1],[0,0,0],[.5,0,0]):
   data=DES@p;np.testing.assert_allclose(nnls(DES,data)[0],p,atol=1e-11)
 def test_windows(self):
  y=self.y[:90].copy()
  self.assertEqual(fit(y)[1][-1,1],2)
  y[44]=0
  self.assertEqual(tuple(fit(y)[1][-1,:2]),(1,1))
  self.assertFalse(fit(y)[0])
  self.assertEqual(base(y[:46])[1],-1)
  self.assertEqual(base(y[:46])[0],fsum(y[:46])/45)
 def test_break(self):
  df=pd.DataFrame(dict(ticker='IRAO',date=self.d,rv=self.y))
  d,y=axis(df)[3]
  self.assertEqual(len(y),len(self.d))
  self.assertTrue(np.isnan(y[d==BAD]).all())
  self.assertEqual(base(y[:d.searchsorted(BAD)+1])[1],-1)
 def test_pool(self):
  short=fit(self.y[:22]);long=fit(self.y)
  P,L=pool([short,long]);np.testing.assert_array_equal(P[0,2],P[1,0])
  self.assertTrue((pool([short,short])[0]==0).all())
  self.assertEqual(L[0],0)
 def test_moments(self):
  a=np.array([.1]*4);v=np.array([0.,.3,.5,1.]);y=np.array([4.,0.,np.nan,1.])
  b,C=moments(a,v,y)
  np.testing.assert_allclose(b[:3],[.1,-.2,.1]);np.testing.assert_array_equal(C[:3],v[:3])
 def test_quad(self):
  for A,S,Y in [(-9.,.1,.00015),(0.,.2,1.),(1.,.04,3.)]:
   def integ(n):
    def f(x):return x**n*exp(-x-Y*exp(-x)-.5*(x-A)**2/S)
    return quad(f,A-14*S**.5,A+14*S**.5,epsabs=1e-13,epsrel=1e-13)[0]
   b,C=moments(*[np.array([x]) for x in (A,S,Y)])
   B=integ(1)/integ(0);D=integ(2)/integ(0)-B**2
   print('integral absolute errors',abs(B-b[0]),abs(D-C[0]))
   self.assertLess(max(abs(B-b[0]),abs(D-C[0])),1e-8)
 def test_scale_and_mean(self):
  m=np.array([1.,.3,.2,-.01,.5])[:,None]
  q=np.array([.03]);v=np.array([.6]);s=step(m,q,v,np.array([np.nan]))
  for h in H:
   z=m.copy();z[0]+=log(10)
   np.testing.assert_allclose(forecast(z,v,h),10*forecast(m,v,h))
   np.testing.assert_allclose(forecast(m,v,h),forecast(s,v,h-1))
   np.testing.assert_allclose(forecast(m,v,h),exp(1+.3*exp(-(h+1)/5)+.1-.01*exp(-(h+1)/5)-.05*exp(-2*(h+1)/5)))
 def test_no_step_and_prefix(self):
  d=self.d;y=self.y
  A=[(d,y),(d[::2],y[::2]),(d[::9],y[::9])]
  c=d[101];dates=d[101:110];F=simulate(A,c,dates)
  self.assertTrue(F[-1][2])
  for h in H:
   z=F[0][h]
   self.assertTrue((z[:,2]==z[:,2,:1]).all())
   np.testing.assert_array_equal(z[0,1],z[1,1])
  for t,key in enumerate(dates):
   cut=[(u[u<key],v[u<key]) for u,v in A]
   rep=[(u,np.where(u>=key,9999,v)) for u,v in A]
   for other in (cut,rep):
    out=simulate(other,c,np.array([key]))
    for h in H:np.testing.assert_array_equal(out[0][h][0],F[0][h][t])
 def test_empty(self):
  with self.assertRaises(ValueError):base(np.zeros(50))
 def test_initial(self):
  s=simulate([(self.d,self.y)],self.d[22],self.d[22:23])
  for h in H:np.testing.assert_allclose(s[0][h],fsum(self.y[:22])/22,rtol=1e-14)
if __name__=='__main__':unittest.main()
