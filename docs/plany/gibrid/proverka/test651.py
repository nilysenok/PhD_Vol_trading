from core651 import *
from test650 import Flow,Tetrad,Ordered,Marginals,Online,unittest
class Dual(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days[120:180]
  self.a=check(self.days,self.u.ax,22)[0]
  self.xp=np.exp(self.u.rng.uniform(-2,2,(60,17)))
  self.t=self.u.rng.uniform(-1,1,(3,3))
 def test_flat(self):
  for xp in [np.ones_like(self.xp),1+1e-14*self.xp]:
   B,data=setup(self.a,xp)
   assert not B[:,:,:18].any() and not data[3].any()
  for v in [self.xp,np.zeros_like(self.xp)]:
   a=self.a.copy();a[:,:,0]=v
   B,data=setup(a,self.xp)
   assert not B[:,:,:6].any() and not data[3][:,0].any()
  with self.assertRaises(AssertionError):setup(self.a,-self.xp)
 def test_shape(self):
  B,data=setup(self.a,self.xp)
  for t in (self.t,np.ones((3,3)),-np.ones((3,3)),np.zeros((3,3))):
   r=actions(data,t)[0]
   np.testing.assert_allclose(r[:,:,[0,1,2,4,5]].sum(-1),0.,atol=1.e-12)
   xp=self.xp[:,None,None,:]
   np.testing.assert_allclose((xp/(1+r[:,:,[0,1,3]])).sum(-1)/xp.sum(-1),1.,atol=1.e-13,rtol=0.)
   np.testing.assert_allclose(actions(orient(self.a,self.xp*13),t)[0],r,atol=1.e-13,rtol=0.)
   if not t.any():assert not r.any()
   else:
    for k in range(1,6):assert (np.max(abs(r[:,:,0]-r[:,:,k]),axis=(0,2))>1.e-12).all()
 def test_degenerate(self):
  xp=self.xp
  d=orient(self.a,xp)
  r=actions(d,self.t)[0]
  for i in [0,1]:
   assert (np.log1p(r[:,:,i]).mean(-1)<0).all()
  assert (np.abs(r[:,:,0,:15].mean(-1))>1.e-8).any()
 def test_future(self):
  d=self.days
  A=self.u.ax
  a=self.a
  other=query(d,[(ds,np.where(ds>=d[40],1.,z)) for ds,z in A],22)[0]
  xp=self.xp.copy();xp[41:]*=300.
  for z,x in [(other,xp),(other[:41],xp[:41])]:
   np.testing.assert_array_equal(setup(a,self.xp)[0][:41],setup(z,x)[0][:41])
 def test_fit(self):
  B,data=setup(self.a,self.xp)
  row=pack_rows(self.days,self.u.ax,22,B,data,self.xp)
  with self.assertRaises(AssertionError):train([row],self.days[20])
  t,m=train([row],self.days[-1]+1)
  assert len(m)==9 and t.any()
  assert solve(np.ones(1)*.1,np.array([1.]),np.ones(1))==(0.,0.)
  for x in [-.1,.1]:assert solve(np.array([x]),np.array([500.]),np.ones(1))==(-np.sign(x),0.)
  p=np.broadcast_to(self.xp[:,:,None],(60,17,5))
  out=issue(p,data,t)[0];assert (out>0).all() and out.shape==(60,17,23)
  assert not train([],self.days[0])[0].any()
if __name__=='__main__':unittest.main()
