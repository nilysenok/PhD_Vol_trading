"""Reuse all independent tests, additionally certify interval/exact agreement."""
import unittest
from fractions import Fraction as Q
import synthetic, bounded, kernel
synthetic.a=bounded
class Additional(unittest.TestCase):
 def test_interval_matrices(self):
  X,Y,E=synthetic.Tests().sample();w,reason=kernel.weights(E);iw,_=bounded.profile_weights(E,128)
  for name in kernel.MODELS:
   exact=kernel.system(X,Y,w[name]);outer=bounded.interval_system(X,Y,iw[name])
   self.assertEqual(exact['keep'],outer['keep'])
   for erow,irow in zip(exact['A'],outer['AI']):
    for value,(lo,hi) in zip(erow,irow):self.assertLessEqual(lo,value);self.assertLessEqual(value,hi)
   for value,(lo,hi) in zip(exact['b'],outer['bI']):self.assertLessEqual(lo,value);self.assertLessEqual(value,hi)
 def test_models_and_queries(self):
  r,y=synthetic.Tests().records(24);a=kernel.fit(r,y);b=bounded.fit(r,y)
  for rec in r:
   x,z=kernel.predict(a,rec),bounded.predict(b,rec);self.assertEqual(x,z)
if __name__=='__main__':
 suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(synthetic.Tests),unittest.defaultTestLoader.loadTestsFromTestCase(Additional)])
 result=unittest.TextTestRunner(verbosity=2).run(suite);raise SystemExit(not result.wasSuccessful())
