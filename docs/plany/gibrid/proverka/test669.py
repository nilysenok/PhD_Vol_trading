from test668 import Joint,Masks,Wait,unittest
from core669 import *
class Units(unittest.TestCase):
 def setUp(self):
  self.ds=d=np.datetime64('2014-02-01')+np.arange(100)
  self.frame=pd.DataFrame(dict(ticker=np.repeat(NAMES,100),date=np.tile(d,17),rv=np.full(1700,1.e-10)))
  self.y=self.frame.rv.to_numpy().reshape((17,100))
 def test_donors(self):
  self.y[2:,25:50]*=3
  d,x,steps,e=exposure(self.frame,self.ds[-1])
  assert e[47,0,3]==3 and e[47,0,6]==1/3 and e[25,0,3]==1
  self.y[0,26:50]*=5
  e2=exposure(self.frame,self.ds[-1])[-1]
  np.testing.assert_array_equal(e[:,0,3],e2[:,0,3])
  self.y[1:,50]=0
  e3=exposure(self.frame,self.ds[-1])[-1]
  assert e3[51,0,0]==0 and e3[51,0,3]==1
  np.testing.assert_array_equal(e2[50,0],e3[50,0])
 def test_past(self):
  self.y[2,25]=1.e-8
  self.y[0,45]=0
  g=exposure(self.frame,self.ds[-1])[-1]
  assert g[48,2,7]<1 and g[49,2,7]==1
  assert g[68,0,8]==0 and g[68,0,7]==1
  assert (g[22,:,5:8]==1).all()
  self.y[:]*=2
  e=exposure(self.frame,self.ds[-1])[-1]
  np.testing.assert_array_equal(g[:,:,5:8],e[:,:,5:8])
 def test_stages(self):
  self.y[:,22:]=np.random.default_rng(42).integers(1,500,size=(17,78))*1.e-12
  raw=self.frame
  a=fullpath(raw,self.ds[74])
  b=core668.fullpath(raw,self.ds[74])
  np.testing.assert_array_equal(a[2],b[2])
  for k in (1,7,13):np.testing.assert_array_equal(a[3][:,:,:,k],b[3][:,:,:,6])
  assert not np.array_equal(a[3][:,:,:,0],a[3][:,:,:,2])
  self.y[:,74:]*=30
  c=fullpath(raw,self.ds[-1])
  for p,q in zip(a,c):np.testing.assert_array_equal(p,q[:74])
  cutpath(raw,self.ds[42:93],c)
 def test_marks(self):
  n=48;ex=np.tile(np.linspace(.2,3,n)[:,None],(1,3))
  r=np.tile(np.array([1.,0.,1.,0.,-1.,-1.,1.]),(n,1))
  r[:,6]=1/ex[:,0]
  z=scaled(r,ex)
  ref=r.copy();ref[:,6]=1
  np.testing.assert_allclose(z[:,:,0],filterpath(ref)[:,:,6],atol=1.e-14)
  v=scaled(ref,ex)
  assert v[-1,0,0]>z[-1,0,0]
  np.testing.assert_array_equal(v[:,:,1],filterpath(ref)[:,:,6])
 def test_jacobian(self):
  from scipy.integrate import quad
  for s in [.25,2.,4.]:
   self.assertAlmostEqual(quad(lambda z:np.exp(logdensity(2,5,s*z)+np.log(s)),0,np.inf)[0],1.)
if __name__=='__main__':unittest.main()
