from core818 import *
import unittest
def toy(y,t=2.,scale=1.,names=1):
 a=np.arange(len(y))
 return calc(a%names,a//names,np.array(y)*scale,np.ones(len(y))*scale,np.broadcast_to(t,a.shape)*scale,a,True)
class Test(unittest.TestCase):
 def test_equal(self):
  p,o=toy([2,4,5,3],[2,2,2,1])
  self.assertEqual((o['k0'],o['k1'],o['k2'],o['k2w'],o['severity']),(1,1,2,1,2))
  self.assertEqual(toy([2,4,5,3],[2,2,2,1],8), (p,o))
  self.assertEqual(calc(np.zeros(4,int),np.arange(4),np.array([2,4,5,3]),np.array([2,2,2,1]),np.ones(4),np.arange(4),True),(p,o))
 def test_band(self):
  self.assertEqual(toy([2,3],1)[1]['noBand'],1)
  self.assertEqual(toy([2,6])[1]['noHit'],1)
  g=np.nextafter(1.,2.)
  self.assertEqual(toy([2*g],g)[1]['k1'],1)
  with self.assertRaises(AssertionError):toy([1],np.nan)
 def test_shared(self):
  for m in (8,9):
   p,o=toy([6]*m,names=m)
   self.assertEqual((p[0]['sync'],o['sync'],o['eff'],o['share']),(2*(m==9),2*m*(m==9),1,1))
 def test_gate(self):
  self.assertEqual(toy([])[1]['n'],0)
  v=[1,3,7,5]*25
  t=np.repeat(v,17)
  o=toy(t,names=17)[1]
  self.assertTrue(o['Q'] and o['R'] and o['S'])
  self.assertEqual(toy(t[:34],names=17)[1]['S'],0)
