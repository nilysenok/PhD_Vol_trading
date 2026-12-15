from core638 import *
from test618 import Ordered,Marginals,Online
import pandas as pd
import unittest
class Slots(unittest.TestCase):
 def setUp(self):
  self.d=d=np.datetime64('2015-04-01')+np.arange(180)
  self.rng=r=np.random.default_rng(639)
  self.ax=[(d,np.exp(r.normal(size=len(d)))) for i in range(17)]
  self.arr={h:np.exp(.5*r.normal(size=(len(d),17,5))) for h in H}
  self.R=r.normal(size=(len(d),17,51))
  self.R[r.random(self.R.shape)<.08]=np.nan
  self.R=np.stack((self.R,np.exp(r.normal(size=self.R.shape))),axis=-1)
 def test_dates(self):
  d=np.datetime64('2015-01-19')+np.arange(4)
  t=d[:,None]+(600+np.arange(51)*10)*np.timedelta64(1,'m')
  t=t.ravel().astype('datetime64[s]');t[0]+=np.timedelta64(1,'s')
  p=np.ones_like(t,float);z=p*1.1;z[1]=0;z[2]=1.
  val=grid(d,d[:3],t,p,z)
  assert np.isnan(val[0,:2]).all() and val[0,2]==0 and np.isnan(val[[1,3]]).all()
  np.testing.assert_array_equal(grid(d,d[:3],t,p*4,z*4),val)
  z=packed(d,d[:3],t,p,z,3*p)
  np.testing.assert_array_equal(z[...,0],val);assert z[0,2,1]==3
 def test_formula(self):
  v=np.ones((26,17,51,2))
  v[:,:,:,1]=4;v[:,:,26,0]=2;v[:,:,26,1]=2
  v[-1,:,::2,0]=0;v[-1,1:,1,0]=3;v[-1,0,1,1]=8;v[-1,0,2,1]=12
  d=self.d[:26]
  def get():return inputs(self.d[26:27],d,v)[0][0,0]
  x=get()
  np.testing.assert_allclose(x,[16,1,1,16,16,.5,.2,0,(-1/3-.5)/2,(-7/9+1/7)/2,-1/3,.125,.125,-0+1/4],atol=1.e-14)
  v[...,1]*=16;v[...,0]*=8
  np.testing.assert_allclose(get(),x,atol=1.e-14)
  v[-1,0,1,0]=0;v[-1,0,5,0]=4
  y=get();assert y[10]==-1
 def test_mask(self):
  v=np.ones((25,17,51,2))
  d=self.d
  z,prev,w,tot=inputs(d[:26],d[:25],v)
  assert (z[:12,:,2]==0).all() and (z[12:,:,2]==1).all()
  assert (w[-1]==[d[2],d[23]]).all() and np.isnat(w[:2]).all()
  v[2:14,0,26,1]=0
  v[-1,8:,2,1]=0
  x,_,_,tot=inputs(d[25:26],d[:25],v)
  assert x[0,0,0]==7 and x[0,0,1]==1 and x[0,0,2]==0 and tot['personal']==10
  v[2,0,26,1]=1;v[-1,8,2,1]=1
  assert inputs(d[25:26],d[:25],v)[0][0,0,2]==1
  v[:-1,0,26,0]=0
  assert inputs(d[25:26],d[:25],v)[0][0,0,2]==0
 def test_mirror(self):
  d=self.d;z=inputs(d,d,self.R)[0]
  for j,i in np.argwhere(z[:,:,2]>0)[::37]:
   k=int(z[j,i,1]);ds=self.R[max(0,j-23):j-1];now=self.R[j-1];pool=[]
   for b in range(17):
    valid=True
    for t in (k-1,k,k+1):
     valid &= np.isfinite(now[b,t,0]) and now[b,t,1]>0
     for l in (t,(t+25)%51):
      hist=ds[:,b,l];hist=hist[np.isfinite(hist[:,0])&(hist[:,1]>0)]
      valid &= len(hist)>=11 and np.abs(hist[:,0]).sum()>0
    if valid and b!=i:pool.append(b)
   assert len(pool)==z[j,i,0] and i not in pool
 def test_future(self):
  d=self.d
  x,z,w,_=inputs(d,d,self.R)
  for n in (0,1,25,90,179):
   R=self.R.copy();R[n:]=1.e3;R[n:,0,0,:]=np.nan
   for ds,r in [(d[:n],self.R[:n].copy()),(d,R)]:
    a,b,c,_=inputs(d[:n+1],ds,r)
    for u,v in [(a,x),(b,z),(c,w)]:np.testing.assert_array_equal(u,v[:n+1])
  assert np.isnat(z[0]) and (z[1:]==d[:-1]).all()
 def test_zero(self):
  X=np.ones((70,15));X[:,0]=16;X[:,-1]=0
  s=self.d[:70]
  b,n,m=solve([(s,s+1,X,np.ones(70)*2)],s[-1]+2,{},[],[])
  assert n[0]==70 and n[1]==0 and not any(np.any(k) for k in b.values())
 def test_cold(self):
  X=np.zeros((100,18));X[:,0]=1.
  assert fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3]==.5
  b,n,m=solve([],self.d[0],{},[],[])
  assert n.sum()==0 and not m.any()
 def test_branch(self):
  import score638 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;ax=self.ax
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=self.arr[h][lo:hi]
    X=inputs(days,d,self.R)[0]
    beta=solve(mem,days[0],{},[],[])
    X,F=predict(path,X,beta)
    if mem:
     for label in 'AIV':
      for other in RULES[:6]+[label+j for j in 'LEGU']+[r+'R' for r in 'AIV' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10,(label,other,h))
    else:
     mem.append(labels(ax,days,h,X,path))
     with self.assertRaises(AssertionError):solve(mem,days[-1],{},[],[])
     self.assertTrue((F[:,:,5:]==F[:,:,[1]]).all())
    key=dict(branch='synthetic',block=tag)
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(ax) for s,v in zip(ds,y) if s in days])
    Y=suite.split(key,days,frame,ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
