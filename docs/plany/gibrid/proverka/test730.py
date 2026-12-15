from core730 import *
from core728 import prior
import unittest
def close(a,b):np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)
class Check(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  self.s=self.d[-68:];rng=np.random.default_rng(815)
  self.ax=[]
  for j,name in enumerate(NAMES):
   d=self.d if j else np.delete(self.d,-18)
   y=rng.exponential(size=len(d));y[-31]=0.
   if name=='IRAO':y[d==np.datetime64('2015-01-20')]=np.nan
   self.ax.append((d,y))
  self.args=np.full(17,.003),np.full(17,.1),np.full(17,22)
 def test_windows(self):
  ok,d,donors,a=mask(self.ax,self.s)
  assert ok[-30,1] and ok[-28,1] and not ok[-27,1]
  assert not ok[-17,0]
  assert (np.diagonal(donors,axis1=1,axis2=2)==0).all()
  assert not ok[(self.s>np.datetime64('2015-01-20'))&(self.s<=np.datetime64('2015-02-13')),3].any()
  no=[(ds,(x if i<8 else x*0)) for i,(ds,x) in enumerate(self.ax)]
  assert not mask(no,self.s)[0].any()
 def test_degenerate(self):
  x=np.ones((40,16));s=self.s[:40]
  model=projection([(s,np.zeros(40,int),s+1,np.ones(40),x)])
  assert not any(t['identified'] for t in model[-1])
  g,q=issue(np.ones((4,17,16)),np.ones((4,17)),np.ones((4,17),bool),model)
  close(g,1.)
  z=prior(self.ax,self.s,*self.args)
  fake=[(ds,np.ones_like(y)) for ds,y in self.ax]
  k=features(mask(fake,self.s),z,z[0][:,:,0],1)
  close(k[:,:,10:],0.)
 def test_causal(self):
  m=mask(self.ax,self.s)
  z=prior(self.ax,self.s,*self.args)
  for j,h in enumerate(H):
   x=features(m,z,z[0][:,:,j],h)
   y,v,ok=target(self.ax,self.s,m[0],h)
   assert not ok[-h:].any()
   i,t=np.nonzero(ok)
   mem=[(self.s[i],t,v[ok],y[ok]/z[0][:,:,j][ok],x[ok])]
   model=projection(mem)
   out,_=issue(x,z[0][:,:,j],m[0],model)
   assert (out>0).all()
   for k in (0,-1,35):
    cut=self.s[k]
    for ax in [[(d[d<cut],a[d<cut]) for d,a in self.ax],[(d,np.where(d>=cut,100.,a)) for d,a in self.ax]]:
     now=self.s[[k]];alt=mask(ax,now)
     zp=prior(ax,now,*self.args)
     q=features(alt,zp,zp[0][:,:,j],h)
     np.testing.assert_equal(q,x[[k]])
     np.testing.assert_equal(issue(q,zp[0][:,:,j],alt[0],model)[0],out[[k]])
 def test_sign(self):
  w=np.ones(30);z=np.ones(30)
  assert optimize(z,w,np.zeros(30))[0]>0
  assert optimize(z,w,2*z)[0]<0
  assert optimize(z,w,z)[0]==0
if __name__=='__main__':unittest.main()
