from core817 import *
import unittest
class Checks(unittest.TestCase):
 def test_relation(self):
  x=np.arange(-4.,5.);z=np.column_stack([x,x,x*2])
  r,h,q=curvature(x,z,np.ones_like(x),0.,0.)
  self.assertLess(r['fresh'],1e-20)
  x[:]=0
  r,h,q=curvature(x,z,np.ones_like(x),0.,0.)
  self.assertEqual((r['eff'],r['shrink1'],r['fresh']),(0,1,0))
  self.assertEqual(concentration(np.array([0.,3.,0.])),(1,1))
 def test_grad(self):
  p=44*np.eye(17)-22/17
  np.testing.assert_allclose(np.diag(p),lam)
  np.testing.assert_allclose(p.sum(0),22)
  x=np.arange(-5.,6.);z=np.ones((len(x),2));old=np.ones(len(x)+2)
  def result():return curvature(x,z,old[:len(x)],0.,0.)[0]
  r=result();old[-2:]=19;self.assertEqual(r,result())
 def test_both(self):
  b=np.ones(6);x=np.array([2.,2.,2.,2.,1.,2.]);h=hinge(b,x)
  f=np.array([1.,2.,1.,h[3],1.,1.]);q=np.array([2.,1.,h[2],1.,1.,.8])
  r=crossing(b,x,f,q,b,menu(b,x,f),menu(b,x,q))
  self.assertEqual([r[k] for k in ('equal','tie','still','away','toward','hit','toB','toX')],[1,1,0,1,3,2,2,2])
  self.assertAlmostEqual(r['positive'],r['harm'])
