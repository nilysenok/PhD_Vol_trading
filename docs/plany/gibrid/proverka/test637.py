from core637 import *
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
 def test_dates(self):
  d=np.datetime64('2015-01-19')+np.arange(4)
  t=d[:,None]+(600+np.arange(51)*10)*np.timedelta64(1,'m')
  t=t.ravel().astype('datetime64[s]');t[0]+=np.timedelta64(1,'s')
  p=np.ones_like(t,float);z=p*1.1;z[1]=0;z[2]=1.
  val=grid(d,d[:3],t,p,z)
  assert np.isnan(val[0,:2]).all() and val[0,2]==0 and np.isnan(val[[1,3]]).all()
  np.testing.assert_array_equal(grid(d,d[:3],t,p*4,z*4),val)
 def test_formula(self):
  y=self.R[:2];x=stats(y)
  for row in range(2):
   for j in range(17):
    q=[]
    for k in range(1,50):
     group=[np.sign(u[k-1:k+2]) for i,u in enumerate(y[row]) if i!=j and np.isfinite(u[k-1:k+2]).all()]
     if len(group)>=8:q.append((k,len(group),sum(group)))
    k,n,(sm,s0,sp)=max(q,key=lambda r:abs(r[2][1]))
    m,t,p=y[row,j,k-1:k+2];ok=int(np.isfinite([m,t,p]).all())
    h=np.sign(s0);a=h*np.sign(t)
    def f(u,v):return (u-v)**2/(u*u+v*v)-1
    r=[f(s0,sp),f(s0,sm),abs(f(s0,sp)),(1-a)*h*np.sign(p)/2,(1-a)*h*np.sign(m)/2,(1-a)/2]
    r.extend([f(t,p),f(t,m),abs(f(t,p))] if a==1 else [0]*3)
    np.testing.assert_allclose(x[row,j],[len(q),k,ok,n,s0]+(r if ok else [0]*9),atol=1.e-14)
 def test_reverse(self):
  r=np.zeros((3,17,51))
  r[:,:,20]=1;r[:,0,20]=[-1,0,1];r[:,0,21]=-1;r[:,1:10,21]=-1
  a,b=stats(r)[:,0],stats(r[:,:,::-1])[:,0]
  assert (a[:,1]==20).all() and (b[:,1]==30).all()
  np.testing.assert_array_equal(a[:,5::3],b[:,6::3])
  np.testing.assert_array_equal(a[:,8],[-1,-.5,0])
  np.testing.assert_array_equal(a[:,11],[0,0,1])
  np.testing.assert_array_equal(a[:,5:],stats(-4*r)[:,0,5:])
  assert T(2,1)==T(1,2)==.8 and T(0,0)==0
 def test_mask(self):
  v=np.ones((8,17,51));v[0,:,:28]=np.nan;v[1,:,::2]=np.nan;v[2,0]=0;v[3,1:]=0
  v[4,8:]=np.nan;v[5,9:]=np.nan;v[6,1:9]=-1;v[7,0,0]=np.nan
  x=stats(v)[:,0]
  assert not x[:5,2].any() and not x[:5,5:].any()
  assert x[1,0]==0 and x[1,1]==-1 and x[5,2]==1 and x[5,3]==8
  assert x[6,1]==-1 and not x[6,2:].any()
  assert x[7,1]==1 and x[7,2]==0 and x[7,3]==16
 def test_future(self):
  d=self.d
  x,z=features(d,d,self.R)
  for n in (0,1,25,90,179):
   R=self.R.copy();R[n:]=1.e3
   for ds,r in [(d[:n],self.R[:n].copy()),(d,R)]:
    a,b=features(d[:n+1],ds,r)
    np.testing.assert_array_equal(a,x[:n+1]);np.testing.assert_array_equal(z[:n+1],b)
  assert np.isnat(z[0]) and (z[1:]==d[:-1]).all()
 def test_zero(self):
  X=np.ones((70,15));X[:,0]=49;X[:,-1]=0
  s=self.d[:70]
  b,n,m=solve([(s,s+1,X,np.ones(70)*2)],s[-1]+2,{},[],[])
  assert n[0]==70 and n[1]==0 and not any(np.any(k) for k in b.values())
 def test_cold(self):
  X=np.zeros((100,18));X[:,0]=1.
  assert fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3]==.5
  b,n,m=solve([],self.d[0],{},[],[])
  assert n.sum()==0 and not m.any()
 def test_branch(self):
  import score637 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;ax=self.ax
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=self.arr[h][lo:hi]
    X=features(days,d,self.R)[0]
    beta=solve(mem,days[0],{},[],[])
    X,F=predict(path,X,beta)
    if mem:
     for label in 'MIR':
      for other in RULES[:6]+[label+j for j in 'LEGU']+[r+'R' for r in 'MIR' if r!=label]:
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
