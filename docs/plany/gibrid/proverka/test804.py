from core804 import *
import unittest
class Shape(unittest.TestCase):
 def test_shape(self):
  for n in [0,1,39]:
   r,a=moment(np.full(n,1.4));self.assertEqual(r['minus']+r['plus'],0)
  r,_=moment(np.array([.5,1.5]))
  self.assertAlmostEqual(r['H'],.875);self.assertAlmostEqual(r['plus']+r['minus'],.125)
  self.assertEqual(mass(np.array([1.,1.])),(.5,2.,1.))
  self.assertEqual(mass(np.array([0.,1.])),(1.,1.,0.))
 def test_inv(self):
  self.assertEqual(inv([0,1,2],[2,1,0]),3)
  self.assertEqual(inv([0,1e-12],[1,0]),0)
 def test_phases(self):
  x=np.arange(26,dtype=float);y=x[::-1]
  self.assertAlmostEqual(np.mean([pair(x,np.roll(y,i))['before'] for i in range(len(x))]),0.)
  a=np.zeros(25);self.assertFalse(pair(a,a)['ok'])
  a[1]=1;self.assertFalse(pair(a,a)['ok'])
  a[4]=1;self.assertAlmostEqual(pair(a,a)['after'],1-1/24)
 def test_calendar(self):
  d=np.datetime64('2015-03-01')+np.arange(30)
  hist=[(d[:2],np.array([0,2]),d[[5,5]],np.array([3.,4.]))]
  self.assertEqual(table(hist,d[6])[1].shape,(1,17))
  with self.assertRaises(AssertionError):table(hist,d[5])
  y=np.linspace(.1,2,30);z=y.copy();z[20:]=8
  self.assertEqual(base(y[:20]),base(z[d<d[20]]))
  self.assertEqual(moment(y[:20])[0],moment(z[d<d[20]])[0])
if __name__=='__main__':unittest.main()
