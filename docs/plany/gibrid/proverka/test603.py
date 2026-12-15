import unittest
from test602 import Odds,Repeat,Check
from core603 import *
def example(n=22):
 z=np.array([0.,1.,np.nextafter(1.,2.),.5,2.])[np.arange(n)%5]
 return z,np.arange(n)%4
class Severity(unittest.TestCase):
 def test_bound(self):
  self.assertEqual(sums(example(5)[0])[:2],(5,2))
  for n in (0,21,22):
   s,c=estimate(*example(n))
   self.assertEqual(s['ready'],n==22)
   if not n:np.testing.assert_array_equal(c[:,15:],1.)
  for a in (0.,1.,2.):
   s,c=estimate(np.full(30,a),np.zeros(30,int));self.assertFalse(s['ready'])
 def test_unseen(self):
  s,c=estimate(*example())
  np.testing.assert_allclose(c[7,8:15],s['level'])
  self.assertTrue(abs(c[7,-1]-1)>1.e-10)
  K=np.array([[-1,-1],[7,1],[1,7]])
  out,active=apply(np.ones(3),K,(s,c))
  np.testing.assert_array_equal(active,[False,True,True])
  np.testing.assert_array_equal(out[0],1.)
  np.testing.assert_array_equal(out[1,-3:],out[2,2:5])
  self.assertAlmostEqual(out[1,8],c[7,-1])
  self.assertEqual(out[2,1],c[1,14])
 def test_severity(self):
  z,k=example(200);z[1]=1.e8
  s,c=estimate(z,k)
  for j in range(8):
   v=z[k==j];raw=(sum(v)+np.sqrt(len(z))*s['level'])/(len(v)+np.sqrt(len(z)))
   self.assertAlmostEqual(c[j,14]/raw,1.)
 def test_inclusion(self):
  loss={k:3.-2**len(k) for k in SUB};loss['XP']=2.
  parts,totals,costs=mobius(loss)
  self.assertEqual(totals,[3.,3.,1.]);self.assertEqual(costs,dict(P=4.,U=4.,D=4.))
 def test_actual_ratio(self):
  days=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
  y=np.ones((len(days),17));z=y.copy();z[19,3]=np.nan;z[20,4]=0
  X=np.ones((len(days),17,2,3),int)
  samples=labels([(days,a) for a in z.T],days,(None,2*np.repeat(y[:,:,None],3,axis=2),3*y,None),X,5)
  self.assertIn(days[19],samples[3][0]);self.assertNotIn(days[19],samples[3][1]);self.assertIn(0,samples[4][2])
  self.assertTrue((samples[3][2]==.5).all());self.assertTrue((samples[3][3]==7).all())
  self.assertTrue(((samples[3][1]-samples[3][0])==np.timedelta64(5,'D')).all())
if __name__=='__main__':unittest.main()
