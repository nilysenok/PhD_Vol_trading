from core752 import *
from test751 import T,Test
import unittest
class Checks(unittest.TestCase):
 def test_signed(self):
  for p in [0.,1.]:self.assertIsNone(coeff(4,2,12,4,p))
  for t in [0,12]:self.assertIsNone(coeff(4,2,12,t,.5))
  for t in [4,6,8]:
   self.assertAlmostEqual(coeff(4,2,12,t,.25),(2*t-12)/(.25*t+.75*(12-t)))
 def test_sets(self):
  x=[2,2,5,5];a=group(x,[True,True,False,False]);b=group(x,[False,False,True,True])
  assert a[0]==b[0] and a[1]==b[1] and coeff(4,*a,.3)<0<coeff(4,*b,.3)
  assert coeff(4,*a,.3)==coeff(4,2,a[1]*9,a[2]*9,.3)
 def test_formula(self):
  q=lambda x:1/x-1+np.log(x)
  a,g,v,m=map(q,[1.1,.9,.95,1.08])
  assert abs((a-g)+(a-v)+(v+g-a-m)-(a-m))<1.e-15
  assert abs((a-g)+(g-m)-(a-v)-(v-m))<1.e-15 and abs(v+g-a-m)>1.e-6
  self.assertAlmostEqual(q(2.),np.log(2)-.5)
 def test_complete(self):
  d=np.array([22,22]);m=np.array([44,44]);p=np.array([.5,.1])
  for low in (1,0):
   rec=[(i,low if i<11 else 8,22,44) for i in range(24)]
   tags=tally(rec,d,m,25)
   k,neg,bad=cross(rec,d,m,tags,p,np.full((2,6),.02))
   assert bad==2*(not low)
   assert not neg.any()
   np.testing.assert_equal(k[:,:2],1.)
   for j in range(2):np.testing.assert_equal(k[j,2:].reshape(6,7)[:,1:],1+.02*7/(1+7*p[j]) if low else 1.)
   for sub in [rec,rec[:10]]:
    np.testing.assert_equal(cross(sub,d,m,tally(sub,d,m,25),p,np.zeros((2,6)))[0],1.)
   self.assertRaises(AssertionError,tally,rec,d,m,22)
if __name__=='__main__':unittest.main()
