from core748 import *
from test747 import T
import unittest
class Test(unittest.TestCase):
 def test_equal(self):
  z=Moments();x=np.ones(17)*.5
  z.add(x,1+names,np.ones(17,bool),names)
  self.assertEqual(z.days,0)
  np.testing.assert_equal(issue(x,z.fit(False)),0)
  z.add(x,1+names,np.ones(17,bool),0*names)
  a=issue(x,z.fit(True))
  np.testing.assert_allclose(a[:,1],a[:,2],rtol=0,atol=1.e-14)
 def test_moments(self):
  bank=Moments();rand=np.random.default_rng(42)
  for _ in range(45):
   x=rand.uniform(-1,1,17);r=rand.exponential(5,17)
   bank.add(x,r,r>.1,np.zeros(17))
  par=bank.fit(True);self.assertLessEqual(abs(par).max(),.125+1e-13)
  u=issue(x,par)
  for j in range(3):
   k=1+4*j
   rot=par.copy();rot[2*j+2,:17]=np.roll(par[2*j+2,:17],1)
   np.testing.assert_allclose(u[:,k+1]+u[:,k+3],2*u[:,k],atol=1e-14)
   np.testing.assert_equal(u[:,k+2],issue(x,rot)[:,k+1])
   z0=signals(x);z=signals(x[rest])
   beta=par[2*j+2,:17]
   obs=(z[:,j]-z0[j])*(beta[I]-beta[J])
   expected=np.einsum('ij,i->j',A,obs)/17
   np.testing.assert_allclose(u[:,k+1]-u[:,k],expected,atol=1e-14)
  for late in [0.,1000.]:
   import copy
   next0=copy.deepcopy(bank);next0.add(x,late+r,r>.1,np.zeros(17))
   np.testing.assert_equal(issue(x,bank.fit(True)),u)
 def test_risk(self):
  x=np.array([.01,-.2,.03]);y=np.array([.6,.9,1.3]);w=np.array([.25,.25,.5])
  q=lambda y:y-np.log(y)-1
  e=effect(x,y,w,np.arange(3))
  self.assertAlmostEqual(e['gain'],(w*(q(y)-q(y*np.exp(-x)))).sum())
  f=lambda d:3*np.logaddexp(0,d)-2*d
  h=1e-4
  self.assertAlmostEqual((f(h)-f(-h))/(2*h),-.5)
  self.assertAlmostEqual((f(h)+f(-h)-2*f(0))/h**2,.75,places=6)
if __name__=='__main__':unittest.main()
