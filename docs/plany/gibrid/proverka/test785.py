from core785 import *
import unittest
class Test(unittest.TestCase):
 def setUp(self):
  self.v=np.full(17,.3);self.q=np.full(17,.01);self.y=np.ones(17)
  self.z=np.stack([self.y*i for i in [1.,-.1,.1,-.002,.08]])
 def test_polynomial(self):
  z=(*self.z,self.v);x=predict(z);A=predict(pre(self.z,self.v,self.q))
  np.testing.assert_allclose(A,predict(z,p*PHI))
  u=1+p*p
  a,b,c=coeff(u);assert b*b-4*a*c<0
  zero=self.z*0;zero[0]=1.
  za=pre(zero,self.v*0,self.q*0);zb=list(za);zb[0]=zb[0]+1
  count,t=diagnose(predict((*zero,self.v*0)),predict(zb),za,zb,self.y,False)
  assert (t[:,:,4]==1).all() and not t[:,:,5].any()
 def test_event(self):
  za=pre(self.z,self.v,self.q);zb=pre(self.z,self.v*2,self.q)
  x=predict((*self.z,self.v))
  for u in [za,zb]:
   c,m=diagnose(x,predict(u)+renew(u,self.y)[0],za,u,self.y,u is za)
   assert m[:,:,2].sum()>0 and (m[:,:,5].sum()>0)==(u is zb)
  for y in [np.nan,0]:
   y0=self.y.copy();y0[0]=y;assert not good(y0,np.ones(17,bool),True)
  assert not good(self.y,np.ones(17,bool),False)
 def test_trajectory(self):
  ds=np.arange(80).astype('datetime64[D]');y=np.linspace(.09,.24,80)
  def get(y,d,q):return prior([(ds[:len(y)],y)]*17,ds[40:40+d],q,self.v,np.full(17,22))
  a=get(y,19,self.q);b=get(y[:45],6,self.q);z=y.copy();z[45:]=10.;c=get(z,19,self.q)
  for j in range(6):
   np.testing.assert_equal(a[j][:6],b[j]);np.testing.assert_equal(a[j][:6],c[j][:6])
  assert not np.array_equal(a[0],get(y,19,self.q*2)[0])
  assert not np.array_equal(a[0],c[0])
if __name__=='__main__':unittest.main()
