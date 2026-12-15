from core647 import *
import unittest
from test642 import Clocks,Ordered,Marginals,Online
from test646 import Graph as Directed
class Activity(unittest.TestCase):
 def setUp(self):
  u=Clocks();u.setUp();self.u=u
  a=np.random.default_rng(650).uniform(size=u.R.shape)
  u.R[a<.04]=np.nan;u.R[a>.73]=0.
 def test_states(self):
  R=np.ones((4,17,51))
  R[0,1:3,1]=np.nan
  R[1,1,1]=np.nan;R[1,2,3]=np.nan
  R[2,1,1]=0.;R[3,1,0]=0.;R[3,2,0]=np.nan
  q=flags(R)
  assert q[0,0,1]==q[1,0,1] and q[0,0,0]==2*q[1,0,0]
  assert q[0,1,1]==1/400 and q[2,0,3]==1/400 and q[3,0,5]==1/400
  assert q[3,1,5]==0 and q[2,0,5]==0 and q[3,0,1]==0
  R[:,0]=np.nan;np.testing.assert_array_equal(flags(R)[:,0],q[:,0])
 def test_steps(self):
  z=np.arange(40)-20.;w=np.ones_like(z);r=np.exp(z/2.)
  theta,cap,_=optimize(z,w,r)
  gamma,kkt=second(z,w,r,np.zeros_like(z));assert theta==gamma and kkt<1e-8
  assert second(z,w,r,np.full_like(z,.5))[0]==0.
  x=np.array([-.5,.5,.3,.2,0.])
  for a in [-1,0,1]:
   assert np.max(abs(x+(1-2*abs(x))*np.clip(a,-.5,.5)))<=.5
  c=np.array([[1.,-1.],[-1.,1.]])
  assert distance(c,0,1)>1.-1.e-12
  d=self.u.days
  x,y=check(d[120:140],d,self.u.R)[:2]
  s=self.u.R.copy();s[126:]=np.nan
  a,b=query(d[120:127],d,s)[:2]
  np.testing.assert_array_equal(a,x[:7]);np.testing.assert_array_equal(b,y[:7])
 def test_whole(self):
  import score647 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(55,145,'2015Q1'),(145,238,'2016')]:
    days=d[start:stop]
    X,*_=check(days,d,self.u.R)
    fit=regress(mem,days[0])
    path=np.ones((len(days),17,5))
    F,cl=forecasts(path,X,fit)
    if mem:
     for label in 'DQF':
      for mode in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(label+mode)]))>1.e-10
    else:
     assert (F==1.).all()
     mem.append([pairs_for(self.u.ax,days,X,j,h,path[:,:,1]) for j in range(3)])
     with self.assertRaises(AssertionError):regress(mem,days[0])
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.u.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.u.ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
