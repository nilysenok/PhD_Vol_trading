from core636 import *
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
    k,m,e,c=[],[],[],[]
    for s in range(51):
     a=y[row,OTHERS[j],s];u=a[np.isfinite(a)]
     n=len(u)
     if n<8 or not np.isfinite(y[row,j,s]):continue
     k.append(s);m.append(u.mean());e.append(np.square(u).mean())
     c.append(fsum(u[r]*u[b] for r in range(n) for b in range(n) if b!=r)/(n*(n-1)))
    E=sum(e);u=np.array(c)/E;v=np.array(e)/E
    a=np.zeros(51);b=a.copy()
    a[k]=y[row,j,k]/np.linalg.norm(y[row,j,k]);b[k]=np.array(m)/np.sqrt(E)
    def lag(shift,sign):return .5*sum(b[g]*a[g+shift]+sign*a[g]*b[g+shift] for g in range(51-shift))
    check=[(u@u)-sum(u)**2/len(u),v@v-sum(v)**2/len(v),sum(u),sum(a*a*b*b),sum(a*a*np.roll(b*b,-25)),(a@b)**2,lag(1,-1),lag(2,-1),lag(1,1)]
    np.testing.assert_allclose(x[row,j,5:],check,atol=1.e-14)
 def test_reverse(self):
  r=self.R[:6]
  a,b=stats(r),stats(r[:,:,::-1])
  np.testing.assert_allclose(a[:,:,11:13],-b[:,:,11:13],atol=1.e-14)
  np.testing.assert_allclose(a[:,:,13],b[:,:,13],atol=1.e-14)
  np.testing.assert_array_equal(a[:,:,5:],stats(r*4)[:,:,5:])
  impulse=np.zeros((1,17,51));impulse[0,0,2]=1;impulse[0,1:,1]=1
  assert stats(impulse)[0,0,11]==.5
 def test_mask(self):
  v=np.ones((7,17,51));v[0,:,:28]=np.nan;v[1,:,::2]=np.nan;v[2,0]=0;v[3,1:]=0
  v[4,8:]=np.nan;v[5,9:]=np.nan;v[6,1:9]=-1
  x=stats(v)[:,0]
  assert not x[:5,2:].take(0,axis=1).any() and not x[:5,5:].any()
  assert x[1,0]==25 and x[1,1]==0 and x[5,2]==1 and x[6,2]==1
  assert x[6,7]<0 and not x[6,8:].any()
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
  X=np.ones((70,15));X[:,0]=51;X[:,-1]=0
  s=self.d[:70]
  b,n,m=solve([(s,s+1,X,np.ones(70)*2)],s[-1]+2,{},[],[])
  assert n[0]==70 and n[1]==0 and not any(np.any(k) for k in b.values())
 def test_cold(self):
  X=np.zeros((100,18));X[:,0]=1.
  assert fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3]==.5
  b,n,m=solve([],self.d[0],{},[],[])
  assert n.sum()==0 and not m.any()
 def test_branch(self):
  import score636 as suite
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
     for label in 'HAD':
      for other in RULES[:6]+[label+j for j in 'LEGU']+[r+'R' for r in 'HAD' if r!=label]:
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
