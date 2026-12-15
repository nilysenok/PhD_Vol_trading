from core656 import *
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
  a=np.array([0,1,-1,1,1]);b=np.array([1,-1,0,1,0])
  self.assertAlmostEqual(np.mean([sum(a*p) for p in itertools.permutations(b)]),a.sum()*b.sum()/5)
 def test_ties(self):
  x=np.ones((1,17,51))
  H0,n=top(x)
  assert H0[:,:,:13].all() and not H0[:,:,13:].any()
  F,c=chunk(x)
  assert (c[:,:,4]==16*48).all()
  np.testing.assert_allclose(F[:,:,0],(13-169/16)/48)
  assert (F[:,:,12:18]==0).all()
  F,c=chunk(x*0)
  assert not F[:,:,:18].any() and F[:,:,18].all()
 def test_edge(self):
  x=np.full((1,17,51),np.nan);x[:,:,15:19]=1.
  F,c=chunk(x)
  assert not F.any() and (c[:,:,4]==0).all()
  x[:,:,14]=2.
  F,c=chunk(x)
  assert (c[:,:,4]==32).all()
  x[:,8:]=np.nan
  F,c=chunk(x)
  assert not F.any() and (c[:,:8,4]==14).all()
 def test_shift(self):
  v=np.zeros(16,bool);v[[0,4,7,15]]=True
  assert shift(v)[v].tolist()==[4,7,15,0]
  v[0]=False
  assert shift(v)[v].tolist()==[7,15,4]
 def test_direct(self):
  F,c=chunk(self.raw[:2]);R=self.raw[0];H0=top(R)[0];i=4
  for channel in range(3):
   raw=np.zeros(6);m=0
   for j in range(17):
    if i==j:continue
    pooled=[]
    for start in range(0,51,17):
     use=[k for k in range(start,start+16) if np.isfinite(R[[i,j],k:k+2]).all()]
     if len(use)<2:continue
     a=H0[i,use].astype(float);b=H0[j,use].astype(float)
     if channel==1:a*=np.sign(R[i,use]);b*=np.sign(R[j,use])
     if channel==2:a*=(R[i,use]*R[i,np.array(use)+1]<0)
     P=sum(a*b);Q=sum(a)*sum(b)/len(a)
     m+=len(a);pooled.extend(zip(a,b))
     raw+=np.array([P-Q,sum(a*np.roll(b,-1))-Q,P,P,Q,sum(a)])
    if pooled:
     a,b=zip(*pooled);raw[3]-=sum(a)*sum(b)/len(a)
   assert m==c[0,i,4]
   np.testing.assert_allclose(raw/m,F[0,i,cols(channel)],atol=1.e-14)
 def test_future(self):
  dates=self.days[110:205]
  z=self.raw.copy();z[155:]=9
  a=check(dates,(self.days,self.raw))[0]
  b=query(dates,(self.days,z))[0]
  np.testing.assert_array_equal(a[:46],b[:46])
  p=self.u.rng.permutation(17)
  np.testing.assert_allclose(query(dates,(self.days,self.raw[:,p]))[0],a[:,p],atol=1.e-14)
 def test_chain(self):
  import score656 as s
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
