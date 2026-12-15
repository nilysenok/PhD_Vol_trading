from test661 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,Tail,Opening,unittest
from core663 import *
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
   v,a,*_=graph(*z,self.ok,self.r,self.time)
   assert a[0,0,2]==7 and not v[0,0].any()
   assert a[1,0,2]==8 and v[1,0,18] and a[1,0,3]==510
   assert not (a[:,:,3].astype(int)&(1<<np.arange(17))).any()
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
  for i in (0,6):self.tape[i][2][-60:]*=19
  ds,b=assemble(self.tape)
  for x,y in zip(vals,b):np.testing.assert_array_equal(x[:44],y[:44])
  assert np.any(b[0][-1]!=vals[0][-1])
 def values(self):
  return graph(self.time,self.time,self.ok,self.r,self.time)
 def test_activity(self):
  self.r[:]=0
  x,g=self.values()
  assert not x[:,:,:18].any()
  self.r[0,0,2]=1;self.r[1,0,4]=1
  x,g=self.values()
  assert x[0,0,12]==-1 and x[1,0,12]==1 and g[0,0,18]==0 and g[1,0,18]==1
 def test_curve(self):
  self.r[:]=0;self.r[:,:,3]=1;self.r[:,:,4]=-1
  self.r[0,0,:]*=-1
  x,g=self.values()
  assert x[0,0,6]==1 and x[1,0,6]==0 and x[0,0,6]==x[0,0,8]+x[0,0,9]
  np.testing.assert_array_equal(x[0,0,:4],x[1,0,:4])
 def test_flip(self):
  self.ok[:]=self.rng.random(self.ok.shape)>.13
  x,g=self.values()
  self.r*=-1
  y,_=self.values()
  np.testing.assert_array_equal(x,y)
  self.r*=2
  y,_=self.values()
  np.testing.assert_array_equal(x[:,:,12:],y[:,:,12:])
  assert all(len(np.unique(x[:,:,k]))>1 for k in range(18))
  assert tuple(RULES[5:])==tuple(j+k for j in 'SVA' for k in 'RLEGUC')
 def test_median(self):
  x,g=self.values()
  for i in [3,11]:
   for k,j in [(5,8),(6,9),(7,10),(14,15),(16,17),(18,19)]:
    np.testing.assert_array_equal(np.median(np.delete(g[:,:,k],i,axis=1),axis=1),g[:,i,j])
if __name__=='__main__':unittest.main()
