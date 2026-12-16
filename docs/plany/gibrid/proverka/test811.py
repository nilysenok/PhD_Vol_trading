from core811 import *
import unittest
def bar(o=3,h=4,l=2,c=3,v=1):return [o,h,l,c,v]
def code(a=None,b=None,p=None):
 arr=np.zeros((1,51,5));arr[0,:3]=[bar() if p is None else p,bar() if a is None else a,bar() if b is None else b]
 return tuple(encode(arr)[0,0])
class Check(unittest.TestCase):
 def test_order(self):
  for bad in [bar(v=0),bar(h=1),bar(l=0),bar(c=np.nan),bar(o=1),bar(v=np.inf)]:
   self.assertEqual(code(b=bad),(0,0,0))
  self.assertEqual(code(p=bar(h=3,l=3)),(1,0,0))
  self.assertEqual(code(a=bar(o=1,l=1)),(2,0,0))
  self.assertEqual(code(a=bar(h=5,l=1,c=5)),(3,0,0))
  self.assertEqual(code(a=bar(h=5,l=1)),(4,0,0))
  for j,x in enumerate([bar(l=1,c=2),bar(h=5,c=4),bar()]):
   for k,y in enumerate([bar(l=1),bar(h=5),bar()]):
    self.assertEqual(code(x,y),(5+3*j+k,[-1,1,0][j],[1,5,0][j]))
  self.assertEqual(code(bar(h=5),p=bar(h=5)),(13,0,0))
 def test_delay(self):
  for j,x in enumerate([1,5]):
   for t,y in enumerate([3,3,x,6-x]):
    a=bar(h=max(4,x),l=min(2,x),c=x if t else 4)
    b=bar(o=1,l=1,h=5,c=y)
    self.assertEqual(code(a,b),(3,(2*j-1) if not t else 0,1+4*j+t))
 def test_symmetry(self):
  z=np.zeros((2,1,3,4),int)
  z[:,0,:,1]=[[6,10,11],[8,12,7]]
  z[:,0,:,3]=[[1,6,6],[2,5,5]]
  t=stats(z)
  for k in ['A','B','op','om','tp','tm']:self.assertEqual(t[k][0],1)
  self.assertEqual(t['tw'][0],2)
  z[0,0,:,3]=1
  self.assertEqual(stats(z[:1])['tw'][0],0)
  for x in z[:,0,:,1]:
   np.testing.assert_equal(np.sort((x-5)//3),np.sort((x-5)%3))
 def test_network(self):
  z=np.zeros((1,11,3,4),int);z[...,1]=3
  z[:,10,:,0]=1;z[0,0,2,2]=1;z[0,1:10,0,2]=-1
  u,p,s,a=synchrony(z)
  self.assertEqual((u[0,0],p[0,0],s[0,0],a[0,0]),(3,27,9,-9))
  z[:,9,0,1]=0
  self.assertEqual(synchrony(z)[2][0,0],0)
 def test_clock(self):
  d=BAD+np.arange(-1,3)
  t=(d[:,None]+(600+10*np.arange(51))*np.timedelta64(1,'m')).flatten()
  x=np.tile(bar(),(len(t),1))
  x[1]=0
  z=panel(d,[bank(d,t,x)])
  self.assertTrue((z[0,0,:,0]==-1).all())
  self.assertFalse(z[2,0,:,1:].any())
  self.assertEqual(z[1,0,:,1].tolist()[:3],[0,0,13])
  x[102:]=0
  np.testing.assert_equal(z[:3],panel(d[:3],[bank(d,t,x)]))
  np.testing.assert_equal(z[:3],panel(d[:3],[bank(d[:2],t[:102],x[:102])]))
