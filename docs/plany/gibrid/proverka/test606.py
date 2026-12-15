import unittest
from test605 import Check,Odds,Repeat,Severity,Bridge
from core606 import *
from itertools import permutations
class Dependence(unittest.TestCase):
 def test_permutation(self):
  for n in range(7):
   for nh in range(n+1):
    for nd in range(n+1):
     h=np.arange(n)<nh;d=np.arange(n)<nd
     values=[sum(int(a and b) for a,b in zip(h,P)) for P in permutations(d)]
     marks=margins(h,d,np.zeros(n,int))
     self.assertEqual(list(marks[1:]),[Fraction(sum(values),len(values)),min(values),max(values)])
 def test_separate(self):
  x=np.arange(32)%2;d=np.arange(32)//2%2;h=np.arange(32)//4%2
  months=np.repeat(np.array(['2015-01','2015-02','2015-04','2015-07'],dtype='datetime64[M]'),8)
  for ch in 'FRL':
   stat,rows,f=estimate(d+.5,x,h,d,ch,months)
   self.assertTrue(stat['ready'])
   np.testing.assert_array_equal(f[:,0],1.)
   for j in (0,6):self.assertEqual(rows[j]['level'],rows[j+1]['level'])
   off=estimate(d+.5,x,h*0,d,ch,months)
   self.assertFalse(off[0]['ready'])
   np.testing.assert_array_equal(off[2],1.)
 def test_two_groups(self):
  m=np.tile([0,1,3,4],12);h=(m<=1).astype(int);d=(m%3==0).astype(int)
  c=cells(m,h,d)
  np.testing.assert_array_equal(c.sum(2),np.tile([24.,24.],(6,1)))
  self.assertEqual(c[0,1,1],12.)
  self.assertEqual(c[2,1,1],12.)
  self.assertEqual(c[3,1,1],12.)
  d=h.copy()
  c=cells(m,h,d)
  self.assertEqual(c[1,1,1],24.);self.assertEqual(c[3,1,1],12.)
  self.assertEqual(c[4,1,1],24.)
 def test_probabilities(self):
  rng=np.random.default_rng(42)
  for n in (0,21,22,101,500):
   for sig in 'FRL':
    x,h,d=rng.integers(2,size=(3,n))
    t=np.arange('2014-10-01','2017-01-01',dtype='datetime64[D]')[:n]
    model=estimate(.5+d,x,h,d,sig,t)
    for row in model[1]:self.assertLess(abs(row['full']-row['direct']),1.e-12)
    self.assertEqual(model[0]['ready'],n>=22)
    K=np.column_stack([np.arange(-1,8),np.arange(-1,8)])
    out,_=issue(np.ones(9),K,sig,model)
    np.testing.assert_array_equal(out[:,0],out[:,-1]);np.testing.assert_array_equal(out[0],1.)
if __name__=='__main__':unittest.main()
