from core813 import *
import unittest
def grid():
 d=BAD+np.arange(1,23)
 t=(d[:,None]+(600+10*np.arange(51))*np.timedelta64(1,'m')).flatten()
 a=np.random.default_rng(16).uniform(50,60,(len(t),5))
 a[:,1]=61;a[:,2]=49;a[:,4]=0
 return d,t,a
class Checks(unittest.TestCase):
 def test_trend(self):
  self.assertEqual(ranks([2,2,7,10]),(-2,-2,1,3))
  self.assertEqual(geom(w,w),(0,0,1,1,0,0,0,0))
  self.assertEqual(geom((0,)*4,(0,)*4),(0,0,1,1,0,0,0,0))
  a=(1,-3,3,-1)
  self.assertEqual(geom(a,a)[0],8000)
  self.assertEqual(geom(a,a[::-1])[0],-8000)
  self.assertEqual(geom(a,(0,0,0,0))[2:4],(1,1))
 def test_reflection(self):
  a=ranks((1,3,2,4))
  for s,c in [(1,(1,2,4,3)),(-1,(2,1,3,4))]:
   self.assertEqual(geom(a,ranks(c)),(-1920,2400*s,3,2,4800,-4800,4800,4800*s))
 def test_mirror(self):
  m=10**14
  for s in (1,-1):
   self.assertEqual(signs([3*m*s,0],[0,-2*m*s]),(1,s,1,s))
  self.assertEqual(signs([0,0],[1,-1]),(0,0,0,0))
  self.assertEqual(signs([3,5],[0,0]),(0,0,0,0))
  self.assertEqual(signs([2,-2],[1,-1]),(0,0,0,0))
 def test_bound(self):
  d,t,a=grid();_,z=bars(d,t,a)
  self.assertEqual(entry(d,z,19)[1],0)
  self.assertEqual(entry(d-1,z,20)[1],0)
  self.assertEqual(entry(d-1,z,21)[1],2)
  self.assertEqual(entry(d,z,20)[23],25)
  z[0,24:]=-1
  self.assertEqual(entry(d,z,20)[1:3],[2,2**24-1])
  z[4,5]=-1
  self.assertEqual(entry(d,z,20)[1:3],[1,2**24-1-32])
 def test_price(self):
  d,t,a=grid()
  _,u=bars(d,t,a)
  v=a*16;v[:,4]=np.nan
  np.testing.assert_equal(u,bars(d,t,v)[1])
  self.assertTrue((u>=0).all())
  v[0,1]=1;self.assertEqual(bars(d,t,v)[1][0,0,0],-1)
  x=panel(d,[(d,u)])
  a[51*20:]=0
  np.testing.assert_equal(x[:21],panel(d[:21],[bars(d,t,a)]))
  np.testing.assert_equal(x[:21],panel(d[:21],[bars(d[:20],t[:1020],a[:1020])]))
