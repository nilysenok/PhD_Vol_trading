from test749 import T,Test
from exact749B import *
import unittest
class DecimalTest(unittest.TestCase):
 def test_moments(self):
  rng=np.random.default_rng(42)
  banks=[Bank() for _ in marks];obs=[];y=[]
  for t in range(24):
   f=day(rng.uniform(.5,2,17),rng.uniform(.5,2,17))
   mask=np.arange(17)!=t%17
   rhs=np.array(list(map(exact,rng.uniform(-2,1,16))))
   accumulate_day(banks,f,mask,rhs)
   obs.append(f[1][mask]);y.extend(rhs)
  bank=banks[1]
  p=bank.project()
  (_,_,s2),(g,K,err)=p
  D=np.vstack(obs);F=D[:,34:]-D[:,:34]@g
  self.assertLess(np.max(abs(F.T@F/16-K)),Dec('1e-40'))
  self.assertLess(np.max(abs(F.T@np.array(y)/16-(bank.g[34:]-g.T@bank.g[:34]))),Dec('1e-40'))
  model=bank.fit(p)
  act,L=step(f[1],model)
  np.testing.assert_equal(act[:,:2],-act[:,2:])
  self.assertEqual(step(f[1],(model[0]*1000000,))[1],Dec('.5'))
  self.assertEqual(step(f[1],None)[1],Z)
 def test_rank(self):
  banks=[Bank() for _ in marks]
  f=day(np.ones(17),np.ones(17))
  accumulate_day(banks,f,np.ones(17,bool))
  with self.assertRaises(AssertionError):banks[0].project()
 def test_small(self):
  self.assertEqual(check(np.array([1.e-20,0.,0.]),np.array([2.e-20,1.e-30,0.]),1.e-11),(0,2,2))
if __name__=='__main__':unittest.main()
