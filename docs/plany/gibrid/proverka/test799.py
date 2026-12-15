from core799 import *
import unittest
class Track(unittest.TestCase):
 def test_gap(self):
  d=np.datetime64('2016-01-01')+np.arange(30)
  t=(d[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
  p=np.tile(np.linspace(100,120,51),30)
  x=local(d,t,p)
  self.assertTrue((x[:,0]==50).all())
  mask=np.ones(len(p),bool);mask[21]=False;mask[51]=False
  p[22:51]+=200;p[:21]=np.linspace(400,90,21)
  p[0]=300
  b=local(d,t[mask],p[mask]);self.assertEqual(list(b[:2,0]),[48,49])
  self.assertLess(b[0,1],0);self.assertGreater(p[50],p[0])
  q=query(d,d,x)
  self.assertFalse(q[:22].any())
  self.assertTrue((decode(q)[1][-8:]==3**21-1).all())
  z,_=single(d,np.tile([100.,120.],(30,1)),d)
  self.assertEqual(z[-1,4],decode(q)[1][-1])
  for k in [22,29]:
   v=x.copy();v[k:]=0
   np.testing.assert_equal(q[k],query(d,d,v)[k])
   np.testing.assert_equal(q[k],query(d,d[:k],x[:k])[k])
  x[14]=0;self.assertFalse(query(d,d,x).any())
 def test_zero(self):
  u=np.zeros((2,44),int);u[:,:22]=50;u[1,22:]=[1,-1]*11
  ok,z,l,sg,dist,t=decode(u);self.assertFalse(ok[0]);self.assertEqual(l[1],1)
  self.assertEqual(code(u[1,22:].cumsum().tolist())[0],z[1])
  self.assertEqual(len(list(stats(u[:1],np.zeros((1,16)),np.zeros(1)))),3)
 def test_shape(self):
  gen=np.random.default_rng(411)
  for h in H:
   z=np.sqrt(h*(h+1)*np.log1p(1/h))
   self.assertEqual(weights(h,z),1)
   self.assertTrue((weights(h,np.linspace(0,20,500))<1).all())
   a=gen.integers(0,2,(19,21));w=weights(h,gen.random(a.shape)*5)
   u,v=cycle(a,w)
   q=w[0].reshape(3,7);r=a[0].reshape(3,7)
   self.assertAlmostEqual(v[0],sum((q[i,j]-q[i].mean())*r[i,j-1] for i in range(3) for j in range(7))/21)
if __name__=='__main__':unittest.main()
