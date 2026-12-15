from core765 import *
from test762B import Test as GridTests
import unittest
class Test(unittest.TestCase):
 def test_shape(self):
  for a,b in [(0,0),(1,0),(0,1)]:
   self.assertEqual(angles(a,b,0)[:4],(U,U,0,0))
  self.assertEqual(angles(1,1,1)[:3],(-U,U,-4*U))
  self.assertEqual(angles(-2,3,7)[:3],angles(-6,-4,7)[:3])
  for a in [1,2,7,10**11]:
   c=1-F(8*a*a,(1+a*a)**2)
   self.assertEqual(angles(a,1,22)[1],round((2*c*c-1)*U))
  self.assertGreater(angles(1,1,2)[3],angles(30,30,2)[3])
 def test_sparse(self):
  z=[1,2,3,None]+[1,2,3,4]*11+[1,2]
  a,b=vectors(z,2)
  self.assertEqual(len(a),22);self.assertEqual(a[:2],[(1,3),(2,4)])
  self.assertEqual(b[:2],[(1,2),(3,4)])
  raw=local((4,z,0))[0]
  self.assertEqual(raw[1],0);self.assertFalse(any(raw[8:13]))
  self.assertEqual(together([(1,[None]*50,9)])[0],[0]*32)
 def test_shift(self):
  a=(48,[1]*24+[0]*26,1);rows=[a]*10
  self.assertEqual(together(rows[:-1])[0][2],8)
  self.assertFalse(any(together(rows[:-1])[0][25:]))
  t=together(rows)[0]
  self.assertEqual(t[25],4*U);self.assertEqual(t[26],-4*U)
  self.assertEqual(t[25],-t[26]);self.assertEqual(t[27],-t[28]);self.assertEqual(t[29],-t[30])
  self.assertEqual(t[31],-2*U)
  self.assertEqual(t[2],9)
 def test_time(self):
  ds=BAD+np.arange(-60,11)
  def make(seq):return {d:(1,[1,1,1,2]*12+[1,2],1) for d in seq}
  cal=[make(ds) for _ in range(10)]
  a=query(history(cal,ds),ds[[20,61]])
  self.assertFalse(a[1].any())
  z=ds[:20]
  np.testing.assert_equal(a[:1],query(history([make(z)]*10,z),ds[[20]]))
  alt=ds.copy();alt[20:]+=500
  np.testing.assert_equal(a[:1],query(history([make(alt)]*10,alt),ds[[20]]))
 def test_extreme(self):
  a=(0,[0]*50,13)
  r=together([a]*17)[0]
  self.assertEqual((r[0],r[3],r[5],r[6],r[7]),(24,24,U,U,0))
  self.assertEqual(r[8:13],[U,U,U,0,0])
  self.assertEqual(r[13],0)
  self.assertFalse(any(r[25:]))
if __name__=='__main__':unittest.main()
