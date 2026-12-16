import unittest
from core810 import *
def ray(q,b=.5,v=None):
 n=len(q);s=np.arange(n)
 return Ray(np.ones(n),np.full(n,np.exp(b)),np.array(q),np.full(n,1/(17*n)),s,s+2 if v is None else np.array(v))
class Tests(unittest.TestCase):
 def test_zero(self):
  z=ray([1.,2.],0.)
  self.assertFalse(any(z.result().values()))
  self.assertFalse(any(joint([z]*3,'H').values()))
 def test_bounds(self):
  self.assertEqual(ray([.8]).result()['best'],0.)
  r=ray([3]).result();self.assertEqual(r['best'],r['gain'])
 def test_inside(self):
  q=np.exp(.3)
  self.assertAlmostEqual(ray([q]).result()['best'],(q-1-.3)/17,places=15)
 def test_timing(self):
  z=ray([2,2,.5],v=[4,4,5]);r=z.result()
  self.assertAlmostEqual(r['dv'],-.25/51)
  self.assertAlmostEqual(r['ds'],.25/51)
  self.assertEqual(ray([2,2],v=[4,4]).dv,0.)
 def test_groups(self):
  a=ray([2,2]);b=ray([.8,.8]);z=ray([2,2,.8,.8])
  self.assertTrue(joint([z]*3,'V')['sign']==1)
  self.assertTrue(joint([a,b],'I')['sign']==-1)
  self.assertEqual(joint([ray([2])],'V')['sign'],0)
 def test_certificate(self):
  z=[ray([2,1.9,1.8],k) for k in (.4,.6,.8)]
  for f in 'HVI':
   g=joint(z,f)
   self.assertTrue(g['actual']>g['lower']>0.)
