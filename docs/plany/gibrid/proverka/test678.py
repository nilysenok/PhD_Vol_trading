from core678 import *
from test654 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,unittest
import itertools
class Timing(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days
  x=self.u.rng.normal(size=(len(self.days),17,51))
  x[self.u.rng.uniform(size=x.shape)<.1]=np.nan
  self.raw=x
 def test_perm(self):
  for a,b in [(np.array([0,1,-1,1,1]),np.array([1,-1,0,1,0])),(np.array([1,0,0,1,0]),np.array([0,1,1,1,0]))]:
   u=[sum(a*p) for p in itertools.permutations(b)]
   x=a.sum();y=b.sum()
   self.assertAlmostEqual(np.mean(u),x*y/5)
   if min(a)>=0:self.assertAlmostEqual(np.var(u),x*y*(5-x)*(5-y)/100)
 def test_ties(self):
  x=np.ones((1,17,51))
  H0,n=top(x)
  assert H0[:,:,:13].all() and not H0[:,:,13:].any()
  F,c=chunk(x)
  assert (c[:,:,4]==51).all()
  np.testing.assert_allclose(F[:,:,0],(13-169/17)/51)
  F,c=chunk(x*0)
  assert not F[:,:,:18].any() and F[:,:,18].all()
 def test_edge(self):
  x=np.full((1,17,51),np.nan);x[:,:,16:18]=1.
  F,c=chunk(x)
  assert not F.any() and (c[:,:,4]==0).all() and (c[:,:,3]==2).all()
  x[:,:,14]=2.
  F,c=chunk(x)
  assert (c[:,:,4]==2).all()
  x[:,7::2]=np.nan
  F,c=chunk(x)
  assert not F[0,0].any()
 def test_shift(self):
  v=np.zeros(17,bool);v[[0,4,7,16]]=True
  assert shift(v)[v].tolist()==[4,7,16,0]
  v[0]=False
  assert shift(v)[v].tolist()==[7,16,4]
 def test_direct(self):
  F,c=chunk(self.raw[:2]);R=self.raw[0];H0=top(R)[0];i=4
  groups=np.delete(np.arange(17),i).reshape(8,2).T
  for channel in range(3):
   raw=np.zeros(6);m=0;pooled=[]
   for start in range(0,51,17):
    use=[k for k in range(start,start+17) if np.isfinite(R[i,k]) and min(np.isfinite(R[groups,k]).sum(1))>=4]
    if len(use)<2:continue
    wide=np.array([H0[g][:,use].sum(0)>=2 for g in groups])
    a,b=wide.astype(int)
    if channel==1:a,b=wide*np.sign(np.array([(np.sign(R[g][:,use])*H0[g][:,use]).sum(0,where=np.isfinite(R[g][:,use])) for g in groups]))
    if channel==2:a,b=H0[i,use].astype(int),a*b
    P=sum(a*b);Q=sum(a)*sum(b)/len(a)
    m+=len(a);pooled.extend(zip(a,b))
    raw+=np.array([P-Q,sum(a*np.roll(b,-1))-Q,P,P,Q,(sum(a)+sum(b))/2])
   a,b=zip(*pooled);raw[3]-=sum(a)*sum(b)/len(a)
   assert m==c[0,i,4]
   np.testing.assert_allclose(raw/m,F[0,i,cols(channel)],atol=1.e-14)
 def test_groups(self):
  x=np.zeros((1,17,51));x[:,0:5,1]=1.
  a,c=chunk(x)
  x[:,0,1]=0.;b,_=chunk(x)
  np.testing.assert_equal(a[0,0,:12],b[0,0,:12]);assert b[0,0,12]<a[0,0,12]
  x[:,1,1]=-1.;v,_=chunk(x)
  assert v[0,0,6]==0 and v[0,0,0]>0
  x[:,2:5:2,1]=0;x[:,2:5:2,3]=1
  f,j=chunk(x)
  np.testing.assert_equal(j[0,0,6:8],c[0,0,6:8])
  assert f[0,0,0]<a[0,0,0]
 def test_future(self):
  dates=self.days[110:205]
  z=self.raw.copy();z[155:]=9
  a=check(dates,(self.days,self.raw))[0]
  b=query(dates,(self.days,z))[0]
  np.testing.assert_array_equal(a[:46],b[:46])
  p=[0]+[k for j in range(1,17,2) for k in (j+1,j)]
  b=query(dates,(self.days,self.raw[:,p]))[0]
  np.testing.assert_allclose(a[:,0,:18:6],b[:,0,:18:6],atol=1.e-15)
 def test_chain(self):
  import score678 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X=check(days,(d,self.raw))[0]
    fit=regress(mem,days[0])
    path=np.ones((len(days),17,5))
    F,cl=forecasts(path,X,fit)
    if mem:
     for label in 'SVA':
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
