from core797 import *
import unittest
class Size(unittest.TestCase):
 def test_pair(self):
  d=np.arange(24);a=np.full((24,17),30);s=np.array([23]);a[22,1:3]=60
  b=a.copy();b[22,1:3]=[42,90]
  x,ok=strength(d,a,s);y,_=strength(d,b,s)
  np.testing.assert_equal(make(d,a,s),make(d,b,s))
  np.testing.assert_allclose(x[0,0,:6],y[0,0,:6],atol=1.e-14)
  self.assertAlmostEqual(y[0,0,6]-x[0,0,6],2*(1/6)**2/16)
  np.testing.assert_equal(strength(d,b*9,s)[0],y)
  v,on=strength(d,a*0,s);self.assertTrue(on.all());self.assertFalse(v.any())
 def test_future(self):
  d=np.arange(80);u=np.random.default_rng(42).integers(0,250,(80,17))
  s=d[22:];a,on=strength(d,u,s)
  for i in [0,1,25,57]:
   w=u.copy();w[s[i]:]=77
   np.testing.assert_equal(strength(d,w,s)[0][i],a[i])
   np.testing.assert_equal(strength(d[:s[i]],u[:s[i]],s)[0][i],a[i])
  for i in range(17):
   v=u.copy();v[:,i]=-1
   b,o=strength(d,v,s)
   self.assertFalse(o[:,i].any())
   np.testing.assert_allclose(a[:,i,2:],b[:,i,2:],rtol=0,atol=1e-14)
 def test_turn(self):
  d=np.arange(80);u=np.random.default_rng(99).integers(0,40,(80,17))
  s=d[23:];a,on=strength(d,u,s)
  x,ok=build(make(d,u,s),a)
  q=np.random.default_rng(43).random((17,len(s)))
  for mode in modes:
   yz=[]
   for k in ['V','E']:
    y=x[:,:,sets[k]].transpose(1,0,2);y-=y.mean(1,keepdims=True)
    b,r=fit(y,q,mode)
    yz.append(np.einsum('ijr,ir->ij',y,b))
   np.testing.assert_allclose(yz[0],yz[1],rtol=0,atol=1e-11)
if __name__=='__main__':unittest.main()
