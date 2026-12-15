from core761 import *
from test759 import Test as PastTests
import unittest
class Test(unittest.TestCase):
 def test_half(self):
  for j in range(-9,10):self.assertEqual(ratio(j,2),round(F(j,2)))
 def test_age(self):
  row=[0]*44
  a=fact(row,5,0,[P10,0,0,0,0]);b=fact(row,5,0,[0,0,0,0,P10])
  self.assertEqual(a,[P10//4]*2);self.assertEqual(b,[round(F(P10,900))]*2)
  self.assertEqual(fact([P10]*44,5,0,[P10]*5)[0],0)
  self.assertEqual(future([1]*26+[23],22,5),[round(F(11,12)*P10),0,0,0,0])
 def test_groups(self):
  p=[1]+[1,-1]*8;full=[True]*17;d=[(1,)]*17
  self.assertEqual(donor(p,full,d)[0],(8,(-64,64)))
  p[0]=565;self.assertEqual(donor(p,full,d)[0][1],(-64,64))
  p[1],p[2]=p[2],p[1]
  self.assertEqual(donor(p,full,d)[0][1],(-36,64))
  d[0]=(2,);self.assertEqual(donor(p,full,d)[0],(0,None))
  d[0]=(1,);full[0]=False;self.assertEqual(donor(p,full,d)[0],(8,None))
 def test_timing(self):
  row=[P10//3,-P10]+[0]*42
  a,b=forecast(row,5,P10,None);self.assertEqual(a[4],0);self.assertGreater(a[2],0)
  self.assertTrue(all(v-u==P10 for u,v in zip(a,b)))
  a,b=forecast(row,1,P10,(-1,16));self.assertEqual(a[2],a[4]);self.assertEqual(a[1],a[3])
  row[-1]=P10
  a,b=forecast(row,1,P10,(-1,16));self.assertEqual(a[2],a[4]);self.assertGreater(a[1],a[3])
  self.assertEqual(forecast(row,1,0,None)[0][1],forecast(row,1,0,None)[0][3])
  self.assertEqual(forecast([0]*44,5,0,None),[[0]*5]*2)
 def test_future(self):
  t=np.arange(128);x=np.ones(128);x[70]=np.nan
  z=scaled(x)
  self.assertEqual(future(z,70,22),[None]*22)
  self.assertEqual(future(z,92,5),[0]*4+[None])
  with self.assertRaises(AssertionError):mature([4,8],8)
  for end in [None,100]:
   d=t[:end];y=x[:end]
   u=past(rawdata([(d,y)],[100]))[0,0].tolist()
   self.assertEqual(forecast(u,22,0,None),[[0]*5]*2)
   self.assertEqual(paths([(d,y)],[100],5),[(tuple(range(95,100)),)])
   x[100:]=51
if __name__=='__main__':unittest.main()
