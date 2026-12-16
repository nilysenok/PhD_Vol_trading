from core812 import *
from core811 import bank,panel,BAD
import unittest
def grid():
 z=np.zeros((1,17,49,4),dtype='<i8')
 z[:,:10,:,1]=3
 return z
def sample(a,b):
 z=grid()
 z[0,0,0:3*len(a):3,2]=a
 z[0,1,0:3*len(b):3,2]=b
 return transform(z)[0,0,0]
class Check(unittest.TestCase):
 def test_A(self):
  p=sample([1,-1],[1,-1]);n=sample([1,-1],[-1,1])
  self.assertEqual(p[2:8].tolist(),[2,1,1,1,1,1]);self.assertEqual(n[2:8].tolist(),[2,1,1,0,1,-1])
  self.assertEqual(sample([1,1],[-1,1])[6:8].tolist(),[0,0])
 def test_L(self):
  a=[0,1,1,0]
  p=sample(a,[1,0,0,-1]);n=sample(a,[-1,0,0,1])
  self.assertEqual(p[8:14].tolist(),[2,1,1,1,1,1]);self.assertEqual(n[8:14].tolist(),[2,1,1,0,1,-1])
  self.assertEqual(sample([1,1],[0,1])[8],0)
 def test_C(self):
  z=grid();z[0,0,[0,3],2]=1
  cases=[]
  for e in [1,-1]:
   for w in [1,-1]:
    z[0,1:3,0,2]=[e,-e];z[0,1:3,3,2]=[w,-w]
    m=transform(z)[0,0,0]
    self.assertEqual(m[14:16].tolist(),[16,2])
    cases.append(m[-1])
  self.assertEqual(cases,[16,-16,-16,16]);self.assertEqual(sum(cases),0)
  z[0,1:3,3,2]=0;z[0,3:5,3,2]=[1,-1]
  self.assertEqual(transform(z)[0,0,0,14:].tolist(),[16,0,0])
 def test_members(self):
  z=grid();z[0,0,:,2]=1
  self.assertEqual(transform(z)[0,0,0,:3].tolist(),[8,72,0])
  z[0,9,:,0]=1;self.assertFalse(transform(z).any())
  z=grid();z[0,0:2,48,2]=1
  self.assertEqual(transform(z)[0,0,0,2],0)
  z[0,:2,1,2]=1
  self.assertEqual(transform(z)[0,0,:,2].tolist(),[0,1,0])
 def test_time(self):
  d=BAD+np.arange(1,4);t=(d[:,None]+(600+10*np.arange(51))*np.timedelta64(1,'m')).flatten()
  x=np.tile([3.,4,2,3,1],(len(t),1))
  def f(a,b,c):return transform(panel(d,[bank(a,b,c)]*17))
  first=f(d,t,x);x[102:]=0
  np.testing.assert_equal(first,f(d,t,x))
  np.testing.assert_equal(first,f(d[:2],t[:102],x[:102]))
