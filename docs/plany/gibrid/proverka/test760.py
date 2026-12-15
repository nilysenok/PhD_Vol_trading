from core760 import *
from test759 import Test as WindowTests
import unittest
class Test(unittest.TestCase):
 def test_equal(self):
  self.assertEqual(compress([0]*5),[0.]*6)
  self.assertEqual(compress([P10]*5),[.5]*3+[0.]*3)
  a=compress([P10//2,P10,2*P10,0,0]);self.assertEqual(a[4],0)
  self.assertLess(a[3],0);self.assertGreater(a[5],0)
 def test_maturity(self):
  u=[(4,1,1,DQ(1),[DQ(0)]*6)]
  with self.assertRaises(AssertionError):learn(u,4)
  self.assertEqual(act(learn(u,5),0,[0]*6),[0.]*11)
 def test_cold(self):
  z=[(2,0,1,DQ(20),[DQ('0.2')]*6)]
  p=learn(z,3)
  self.assertTrue(all(k[0]==k[2] for k in p[1]))
  self.assertTrue(all(k[1]!=k[2] for k in p[1]))
  self.assertEqual(act(learn([],1),0,[1]*6),[0.]*11)
 def test_roll(self):
  p=([DQ(1)/8]*3,[[DQ(1)/8]+[DQ(i)/128 for i in range(17)]]*3)
  for i in range(17):
   a=act(p,i,[1]*6)
   self.assertEqual(a[2],.375)
   self.assertEqual(a[4],.25+(i-1)%17/128)
 def test_gain(self):
  for u,v in [(.2,.3),(0.,1e-14),(-.1,-.1)]:
   r=DQ('1.51')
   f=lambda t:(1+t).ln()-r*t
   x,y=dec(u),dec(v)
   self.assertLess(abs(sum(parts(r,17,x,y))-(f(x)-f(y))/17),DQ('1e-63'))
if __name__=='__main__':unittest.main()
