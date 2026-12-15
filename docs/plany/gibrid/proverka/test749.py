from core749 import *
from test747 import T
from scipy.linalg import qr
import unittest
class Test(unittest.TestCase):
 def test_zero(self):
  f=design(np.zeros((12,17)))[0].reshape(-1,50)
  f[:,34:]=f[:,:16]
  m=project_fit(f,np.ones(len(f)))
  self.assertLess(m[0]['sigma2'],1.e-16)
  np.testing.assert_equal(residual(f,m),0.)
  self.assertEqual(m[0]['rank34'],m[0]['rank50'])
 def test_turn(self):
  g=np.random.default_rng(42)
  x=g.uniform(-.45,.45,(51,17));v=np.arange(51)[:,None]+np.zeros((51,17))
  ok=g.uniform(size=v.shape)>.14;y=g.uniform(0.,2.,len(v[ok]))
  out=[]
  for q in (Q,mul(Q,qr(g.normal(size=(16,16)))[0])):
   bank=[];f=design(x,q);attach(bank,v,ok,f)
   with self.assertRaises(AssertionError):history(bank,50)
   days,n,w,hist,p=history(bank,51)
   for a,b,m in zip(hist,f,p):
    z=residual(a,m);t=estimate(z,w,y)
    self.assertLess(abs(mul(a[:,:34].T,w[:,None]*z)).max(),1.e-10)
    r,beta,_,cap=actions(residual(b,m),t,q)
    np.testing.assert_equal(r[:,:,:2],-r[:,:,2:])
    out.append(r)
  np.testing.assert_allclose(out[:3],out[3:],atol=1.e-11,rtol=0.)
  z,beta,k,c=actions(np.broadcast_to(Q,(6,17,16)),np.ones(16))
  self.assertEqual((k,c),(0,6))
 def test_cost(self):
  b=np.array([.1,-.3,.5]);w=np.array([.5,.25,.25]);r=np.array([1.,2.,.7])
  q=lambda y:y-np.log(y)-1
  e=effect(b,r,w,np.arange(3))
  self.assertAlmostEqual(e['gain'],np.sum(w*(q(r)-q((1+b)*r))))
  self.assertTrue(2*(w*b*b).sum()/9<e['cost']<2*(w*b*b).sum())
if __name__=='__main__':unittest.main()
