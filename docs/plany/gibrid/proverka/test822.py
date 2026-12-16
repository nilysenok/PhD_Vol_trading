from core822 import *
import unittest
class Test(unittest.TestCase):
 def test_permutation(self):
  for m in range(1,7):
   c=np.arange(1,m+1,dtype=float);c/=sum(c)
   r=np.arange(1,m+1)*.8;b=np.sin(r)
   a=day(c[None],r[None],b[None])
   s=[]
   for p in permutations(b):
    h=np.array(p)
    s.append(sum(c*(r-r*np.exp(-h)-h)))
   self.assertAlmostEqual(a['N'][0],np.mean(s))
   self.assertAlmostEqual(a['perm'][0],np.var(s))
   def prof(u):
    v=u/(u*c).sum()
    return sum(c*(v-1-np.log(v)))
   self.assertAlmostEqual(a['J'][0],prof(r)-prof(r*np.exp(-b)))
   self.assertAlmostEqual(a['J'][0],day(c[None],7*r[None],b[None])['J'][0])
   e=day(c[None],r[None],np.ones((1,m)))
   self.assertEqual(e['J'][0],0.);self.assertEqual(e['A'][0],0.)
 def test_clock(self):
  y=np.array([[2.,0],[3.,5.]])
  v=np.datetime64('2015-03-01')+np.array([[2,1],[9,2]])
  dates,c,r,b=align(y,v,np.ones_like(y),1+y)
  np.testing.assert_equal(dates,v[:,0])
  self.assertEqual(day(c,r,b)['m'].tolist(),[2,1])
  c[:,0]=0
  self.assertEqual(day(c,r,b)['m'].tolist(),[1])
  self.assertEqual(c[0,1],.5)
 def test_episode(self):
  x=np.zeros(55);x[10:20]=1.
  self.assertEqual(stats(x)[-2:],(9.,0.))
  self.assertEqual(stats(x[:25])[-1],0.)
  x[14]=20.;x[16]=-19.
  self.assertLess(stats(x)[-2],stats(x)[-1])
