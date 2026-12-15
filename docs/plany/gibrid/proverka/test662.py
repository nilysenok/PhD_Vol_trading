from test661 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,Tail,Opening,unittest
from core662 import *
class Breaks(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(77)
  self.time=np.ones((40,17),int);self.ok=np.ones((40,17),bool)
  self.r=self.rng.uniform(-1,1,(40,17,5))
  d=np.datetime64('2014-12-25')+np.arange(60)
  ts=(d[:,None]+(600+np.arange(5)*10)*np.timedelta64(1,'m')).ravel()
  self.tape=[(ts,np.exp(self.rng.normal(size=len(ts))),np.exp(self.rng.normal(size=len(ts)))) for i in NAMES]
 def test_channels(self):
  ds=np.datetime64('2015-01-01')+np.arange(19)
  a=[(ds,np.ones(19)) for i in range(17)]
  x=self.rng.normal(size=(19,17,19));x[:,:,18]=1
  for j in range(3):
   for i,(sd,vd,u,_) in enumerate(pairs_for(a,ds,x,j,5)):
    np.testing.assert_array_equal(sd,ds[:-5])
    np.testing.assert_array_equal(vd,ds[5:])
    np.testing.assert_array_equal(u,x[:-5,i,6*j:6*j+6])
 def test_limits(self):
  for col in [0,1]:
   z=[self.time.copy(),self.time.copy()]
   z[col][0,8:]=0;z[col][1,9:]=0
   v,a,*_=graph(*z,self.ok,self.r)
   assert a[0,0,2]==7 and not v[0,0].any()
   assert a[1,0,2]==8 and v[1,0,18] and a[1,0,3]==510
   assert not (a[:,:,3].astype(int)&(1<<np.arange(17))).any()
 def test_zero(self):
  self.r[:]=.5
  v,a,*_=graph(self.time,self.time,self.ok,self.r)
  assert (a[:,:,9:15]==0).all()
  self.r[0,1,0]=.4
  _,a,*_=graph(self.time,self.time,self.ok,self.r)
  assert a[0,0,9]==15/16
  _,b,*_=graph(self.time,self.time,self.ok,-self.r)
  np.testing.assert_array_equal(a[:,:,9],b[:,:,9])
 def test_theta(self):
  self.ok[:]=self.rng.random(self.ok.shape)>.13
  v,a,count,theta,tr=graph(self.time,self.time,self.ok,self.r)
  for t in (0,10,39):
   for j in [0,5,11]:
    active=[l for l in range(t+1) if int(a[l,3,3])&(1<<j) and a[l,3,5]]
    assert count[t,3,j]==len(active)
    for k,m,tt in [(0,6,theta),(2,8,tr)]:
     xs=self.r[active,j,k]-a[active,3,m]
     self.assertAlmostEqual(tt[t,3,j],sum(xs*a[active,3,11])/(22+sum(xs**2)))
  for t,i in np.argwhere(a[:,:,5]):
   donors=[j for j in range(17) if int(a[t,i,3])&(1<<j)]
   coeff=theta[t-1,i,donors] if t else np.zeros(len(donors))
   shift=np.roll(coeff,1)
   self.assertAlmostEqual(a[t,i,13],np.mean((shift-shift.mean())*(self.r[t,donors,0]-a[t,i,6])))
 def test_sigma(self):
  ts,op,c=self.tape[0];dates,_,_,_,_,sigma,ok,_=first(ts,op,c,True)
  assert not ok[:22].any()
  k=dates.searchsorted(BAD)
  assert not ok[k:k+23].any() and ok[k+23]
  assert not first(ts,op,c*0+1,False)[6].any()
  p=op.copy();p[-1]=0
  self.assertRaises(AssertionError,first,ts,p,c,False)
 def test_future(self):
  days,vals=assemble(self.tape)
  ref=check(days[24:44],(days,vals,self.tape))
  for i in (0,6):self.tape[i][1][-60:]*=19
  ds,b=assemble(self.tape)
  for x,y in zip(vals,b):np.testing.assert_array_equal(x[:44],y[:44])
  assert np.any(b[4][-1]!=vals[4][-1])
if __name__=='__main__':unittest.main()
