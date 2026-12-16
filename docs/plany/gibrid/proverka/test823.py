from core823 import *
import unittest
class Test(unittest.TestCase):
 def test_direction(self):
  z=np.arange(3)
  for t,d in [(z,False),(-z,True),(z*0,False),(z+1,True)]:self.assertEqual(geometry(z,t)[2],d)
 def test_sets(self):
  n=10;i=np.arange(n);x=np.ones((n,3));r=i+1.;active=np.ones(17,bool)
  def get():return profile(s,v,i,x,r,active)
  s=np.zeros(n,int);v=s+5
  a,t=get()
  self.assertEqual((t['pair'],t['same'],t['remaining'],t['changed']),(10,10,0.,0))
  self.assertEqual(a[0]['PK'],a[0]['VK']);self.assertEqual(a[0]['effQ'],1.)
  s[0]=1;a,t=get()
  self.assertEqual((t['pair'],t['same'],t['changed']),(0,10,10))
  v[0]=4;self.assertEqual(get()[1]['same'],0)
  v[0]=5;x[0]=.01
  a,t=get();self.assertGreater(a[0]['ratio'],1.)
  r*=2;z,u=get()
  for k in ['QK','XK']:self.assertEqual(z[0][k],a[0][k])
  self.assertEqual(z[0]['VK'],2*a[0]['VK'])
  r[:]=1;self.assertEqual(get()[0][0]['effQ'],0.)
 def test_cold(self):
  e=np.array([],int)
  a,t=profile(e,e,e,np.empty((0,3)),e,np.zeros(17,bool))
  self.assertFalse(any(t.values()))
