from core796 import *
from core746 import label
import unittest,pandas as pd
class Joint(unittest.TestCase):
 def test_newton(self):
  gen=np.random.default_rng(42)
  a=gen.normal(size=(4,23,3))
  a-=a.mean(1,keepdims=True)
  q=gen.random((4,23));b=gen.normal(size=(4,3))*.2
  pen=penalty(4,3,'J')
  g,H,w=calc(a,q,b,pen)
  np.testing.assert_equal(np.diag(pen),np.diag(penalty(4,3,'Dg')))
  def objective(c):
   z=np.einsum('ijr,ir->ij',a,c)
   return (q*np.exp(-z)+z).sum()+sum(c.ravel()*mult(pen,c.ravel()))/2
  for i,v in enumerate(np.eye(12)):
   h=v.reshape(4,3)*1.e-5
   self.assertAlmostEqual((objective(b+h)-objective(b-h))/2.e-5,g[i],places=7)
   np.testing.assert_allclose((calc(a,q,b+h,pen)[0]-calc(a,q,b-h,pen)[0])/2.e-5,H[i],atol=1.e-7)
  blocks=44*np.eye(3)+np.einsum('ijr,ijs,ij->irs',a,a,w)
  inv=np.linalg.inv(blocks);v=g.reshape(4,3)
  m=np.linalg.solve(np.eye(3)-22*inv.mean(0),np.einsum('irs,is->ir',inv,v).mean(0))
  u=np.einsum('irs,is->ir',inv,v+22*m)
  np.testing.assert_allclose(u.ravel(),np.linalg.solve(H,g),atol=1.e-13)
  for mode in modes:
   x,r=fit(a,q,mode);self.assertLessEqual(r,1e-11)
   ix=[0,3,2,1]
   np.testing.assert_allclose(fit(a[ix],q[ix],mode)[0],x[ix],atol=1.e-13)
 def test_tied(self):
  x=np.linspace(-1,1,100);a=np.tile(np.stack([x,x],axis=1),(9,1,1));q=np.ones(a.shape[:2]);q[:,0]=10000
  u=fit(a,q,'J');v=fit(a,q,'L')
  np.testing.assert_allclose(u[0],v[0],atol=1.e-13)
 def test_avail(self):
  ds=np.arange(80);u=np.random.default_rng(51).integers(0,10,(80,17));s=np.arange(10,80)
  z=make(ds,u,s);a,ok=features(z)
  self.assertFalse(a[:13].any());self.assertFalse(ok[:13].any())
  self.assertTrue(ok[13:].all())
  c,i,f=layout(np.arange(17),np.ones((17,10)))
  self.assertEqual(len(i),0)
  self.assertFalse(project(a[:,0],np.ones(10),ok[:,0],np.ones(10))[:13].any())
 def test_clock(self):
  d=pd.date_range('2015-01-15',periods=32);s=d.to_numpy(dtype='datetime64[D]')[:30]
  z=pd.DataFrame(dict(date=np.tile(d,17),ticker=np.repeat(NAMES,len(d)),rv=1.))
  for h in [1,5,22]:
   y,v,m=label(z,s,h)
   self.assertFalse(m[-h:].any());self.assertTrue((v[m]<d[30].to_datetime64()).all())
   self.assertFalse(m[:,3][v[:,3]==BAD].any())
if __name__=='__main__':unittest.main()
