from core640 import *
from test618 import Ordered,Marginals,Online
import pandas as pd
import unittest
class Slots(unittest.TestCase):
 def setUp(self):
  self.d=d=np.datetime64('2015-04-01')+np.arange(180)
  self.rng=r=np.random.default_rng(640)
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
  b,n,m,_=solve([(s,s+1,X,np.ones(70)*2,s,np.broadcast_to(X[:,None,:14],(70,17,14)))],s[-1]+2,{},[],[])
  assert n[0]==70 and n[1]==0 and not any(u['identified'] for u in b.values())
 def test_cold(self):
  X=np.zeros((100,18));X[:,0]=1.
  assert fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3]==.5
  b,n,m,_=solve([],self.d[0],{},[],[])
  assert n.sum()==0 and not m.any()
 def trial(self,a,b,c):
  x=np.zeros((100,17,14));x[:,:3,2]=1
  for i in range(3):
   x[:,i,5]=a*(1+i);x[:,i,6]=b;x[:,i,7]=c
   x[:,i,10]=i*b
  s=self.d[:100]
  y=np.linspace(.4,1.8,len(s))
  t,j=np.where(x[:,:,2]>0)
  lab=np.column_stack([x[t,j],j])
  out=solve([(s[t],s[t]+1,lab,y[t]*(1+j),s,x)],s[-1]+2,{},[],[])
  f=predict(np.ones((100,17,5)),x,out)[1]
  assert (f[:,3:,:]==1).all()
  return f[:,0,5:11],out[0]
 def test_rank(self):
  a,b,c=self.rng.normal(size=(3,100))
  for z in [a,a+1.e-12*b,np.ones(100)]:
   f,m=self.trial(z,b,np.ones(100))
   assert not m['HR']['identified'] and (f[:,0]==1).all()
  self.assertFalse(self.trial(1.e-12*a+2.,b,c)[1]['HR']['identified'])
 def test_invariance(self):
  a,b,c=self.rng.normal(size=(3,100))
  y,_=self.trial(a,b,c)
  for fac in (3.,-4.):
   f,_=self.trial(fac*a,b,c)
   np.testing.assert_allclose(f[:,:4],y[:,:4],atol=1.e-13)
   np.testing.assert_allclose(f[:,5],y[:,5],atol=1.e-13)
   assert abs(f[:,4]-y[:,4]).max()>1.e-7
 def test_membership(self):
  X=np.zeros((3,17,14))
  X[0,[0,3,7,9],2]=1;X[1,3,2]=1
  X[0,[0,3,7,9],5]=[1,3,2,100.]
  X[0,[0,3,7,9],10]=[3,4,8,-20.]
  z,n=design(X,np.arange(17)<9,np.zeros((17,9)),dict(H=0,A=0,D=0))
  np.testing.assert_array_equal(n,[3,1,0])
  for r in z.values():assert not np.any(r[1:]) and not r[0,9]
  np.testing.assert_array_equal(z['HR'][0,[0,3,7]],[-4,-2,6])
  np.testing.assert_array_equal(z['HL'][0,[0,3,7]],[-2,6,-4])
 def test_lim(self):
  b=np.array([[2,-1.,-.6,-.4],[.3,-.2,0.,-.1]])
  np.testing.assert_allclose(restrict(b,'R'),[b[0]/4,b[1]])
  assert not np.allclose(restrict(b,'G').sum(1),0)
 def test_blind(self):
  d=self.d;x=features(d,d,self.R)[0]
  prior=solve([labels(self.ax,d[:90],5,x[:90],self.arr[5][:90])],d[90],{},[],[])
  a=predict(self.arr[5][90:],x[90:],prior)[1]
  for ds,yy in self.ax:yy[90:]=np.nan
  p=solve([labels(self.ax,d[:90],5,x[:90],self.arr[5][:90])],d[90],{},[],[])
  np.testing.assert_array_equal(predict(self.arr[5][90:],x[90:],p)[1],a)
 def test_kkt(self):
  w=np.ones(50);r=np.full(50,9.)
  for sign in (-1,1):
   t,bd,err=optimize(sign*w,w,r)
   assert t==-sign*.5 and bd==.5 and err==0
  assert optimize(w,w,w)[0]==0
 def test_branch(self):
  import score640 as suite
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
      for other in RULES[:5]+[label+j for j in 'LEGUC']+[r+'R' for r in 'HAD' if r!=label]:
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
