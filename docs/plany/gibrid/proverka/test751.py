from core751 import *
from test750 import T
import unittest
class Test(unittest.TestCase):
 def test_round(self):
  for k in [10**30,10**30+1]:
   self.assertEqual(even(2*k+1,2),k+k%2)
   self.assertEqual(Order([2*k+1],[2]).split(k,1)[0],k%2)
 def test_derived(self):
  p=.125;d=.05
  for a in [1,10**50]:
   self.assertEqual(mult(4*a,a,p),mult(4,1,p))
  b=d*mult(4,1,p)
  self.assertAlmostEqual(1+b,(1+3*(p+d))/(1+3*p))
  self.assertEqual(mult(3,0,p),0)
  self.assertEqual(mult(3,1,1.),0)
  self.assertEqual(mult(3,1,0.),0)
  self.assertRaises(AssertionError,mult,3,3,p)
 def test_den(self):
  d=np.array([20,20]);m=d*2;p=np.array([.5,.1])
  for low in [0,1]:
   rows=[(j,low if j<12 else 10,20,40) for j in range(25)]
   tags=tally(rows,d,m,25)
   coeff,den=price_coeff(rows,d,m,p,tags)
   self.assertEqual(den,2 if not low else 0)
   if low:np.testing.assert_equal(coeff[:,1],coeff[:,3])
   np.testing.assert_equal(1+(p-p)[:,None]*coeff,1.)
  np.testing.assert_equal(price_coeff([],d,m,p,tally([],d,m,30))[0],0.)
 def test_math(self):
  b=np.array([-.15,.23,.7,.01]);r=np.array([.05,1.,2.,3.])
  x,c,u,v=parts(r,b)
  q=lambda y:y-1-np.log(y)
  np.testing.assert_allclose(x-c,q(r)-q(r/(1+b)),rtol=0.,atol=1.e-14)
  np.testing.assert_allclose(u-v,x-c,rtol=0.,atol=1.e-14)
  self.assertTrue(c[0]<0 and min(v)>0)
 def test_target(self):
  from core746 import label
  s=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
  x=pd.concat([pd.DataFrame(dict(ticker=t,date=s,rv=1.)) for t in NAMES])
  for h in H:
   y,v,m=label(x,s,h)
   self.assertEqual(v[0,0],s[h])
   self.assertEqual((y>0).sum(),17*(len(s)-h))
if __name__=='__main__':unittest.main()
