from core802 import *
import unittest
class Bounds(unittest.TestCase):
 def test_equal(self):
  B=np.ones(8);y=np.array([.1,1.,2.,4.,.1,1.,2.,4.]);X=B.copy();X[4:]=np.nextafter(1.,2.)
  q=bound(B,X,y,np.zeros_like(B))
  np.testing.assert_equal(q['F'][:4],q['D'][:4]);np.testing.assert_equal(q['F'][:4],q['R'][:4])
  self.assertFalse(q['A'].any());self.assertTrue(q['cap'][0] and q['cap'][3])
 def test_p(self):
  bank=np.exp(np.random.default_rng(108).standard_normal((12,17,4)))
  for h in H:
   z=pressure(bank,h)
   one=bank.copy();one[4:]=1.
   np.testing.assert_equal(z[:4],pressure(one,h)[:4])
   np.testing.assert_equal(z[:4],pressure(bank[:4],h))
 def test_gap(self):
  B=np.ones(3);X=np.full(3,1.2);y=np.array([2.,1.1,.2])
  q=bound(B,X,y,np.full(3,.1))
  self.assertAlmostEqual(q['R'][0],2/3+np.log(.6));self.assertEqual(q['D'][0],0)
  self.assertEqual(q['R'][1],0);self.assertEqual(q['D'][1],q['F'][1])
  g=aggregate(q,np.ones(3)/3,np.ones(3,bool))
  self.assertGreater(min(g['Xgain'],g['Bgain']),g['R'])
 def test_m17(self):
  y=np.ones((5,17));y[2:,0]=0
  mask,w=m17(y);a=y.copy();a[mask]=w
  np.testing.assert_allclose(a.sum(0),1/17)
 def test_grid(self):
  rng=np.random.default_rng(1)
  b,x,y=np.exp(rng.normal(size=(3,70)))
  tau=.5/np.maximum(b,x);p=tau*rng.choice([-1,0,1],70)
  q=bound(b,x,y,p)
  d=np.linspace(-1.,1.,20001)[:,None]*tau
  f=np.log1p(x*d)-y*d;r=np.minimum(f,np.log1p(b*d)-y*d)
  for k,z,mode in [('F',f,True),('R',r,True),('A',f,p*d>0),('RA',r,p*d>0),('D',f,(x-b)*d>=0),('RD',r,(x-b)*d>=0)]:
   gap=q[k]-np.where(mode,z,0).max(0)
   self.assertTrue(gap.min()>-1e-12 and gap.max()<1e-8)
if __name__=='__main__':unittest.main()
