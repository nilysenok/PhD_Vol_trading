import unittest
from core686 import *
from test681 import toy,Trials
class Cases(unittest.TestCase):
 def setUp(self):
  self.raw=toy();self.a=panel(self.raw)
  self.ds=self.a.d[245:320]
 def test_cut(self):
  for h in H:
   x,g,u=check(self.raw,self.a,self.ds,h)
   assert u
   raw=self.raw.copy()
   raw.loc[raw.date>=pd.Timestamp(self.ds[0]),'rv']*=1e6
   X,_=features(panel(raw),245,self.ds,h)[:2]
   np.testing.assert_equal(X[0],x[0])
   future=panel(raw[raw.date<pd.Timestamp(self.ds[0])])
   b,v=train(future,245,h)
   assert all((t.v<245).all() for t in b)
 def test_own(self):
  r=self.raw.copy()
  r.loc[r.ticker==NAMES[2],'rv']*=7.
  b=panel(r)
  np.testing.assert_equal(self.a.X[:,2],b.X[:,2])
  for h in H:
   np.testing.assert_equal(train(self.a,245,h)[0][2].d[:,:2],train(b,245,h)[0][2].d[:,:2])
 def test_personal(self):
  r=self.raw[~((self.raw.ticker==NAMES[0])&(self.raw.date==pd.Timestamp(self.ds[0])))]
  b=panel(r)
  x=features(b,245,self.ds,22)[0]
  assert x[0,0,-1] and not x[1,0,-1] and x[23,0,-1]
  k=b.d.searchsorted(market681.BAD)
  assert not b.ok[k+1,NAMES.index('IRAO')]
 def test_constant(self):
  r=self.raw.copy();r.rv=.001
  X,g,u=check(r,panel(r),self.ds,1)
  assert not u and not X.any()
  assert all(t['SM']==0 for t in g)
 def test_common(self):
  data,ok=train(self.a,245,5)
  assert ok
  for J in ((0,1),(0,1,2),(0,2)):
   p,s=ridge(data,J,False);q,v=ridge(data,J,True)
   np.testing.assert_equal(p,q)
   for i,t in enumerate(data):
    d=t.d[:,J]-t.mu[list(J)]
    expected=np.linalg.lstsq(np.vstack([d,np.sqrt(22)*np.eye(len(J))]),np.r_[t.y-t.base,np.sqrt(22)*p],rcond=None)[0]
    np.testing.assert_allclose(v[i],expected,atol=1.e-12)
   p,s=ridge([data[0]]*17,J,False)
   np.testing.assert_allclose(s[0],p,atol=1.e-12)
 def test_linear(self):
  t=train(self.a,245,1)[0][0]
  t.y[:]=1.;t.base=1.
  p,v=ridge([t]*17,(0,1),True)
  assert not v.any()
  mu,tau,F=integrate(t,t.x)
  assert abs(tau-F).max()>1e-5
  assert not (v[0,1]*(tau-F)).any()
  x=np.ones((len(t.y),3))*.4
  t.x=x
  mu,tau,F=integrate(t,x[:1])
  np.testing.assert_allclose([mu[0],tau[0]],t.mu[:2])
 def test_joint(self):
  t=train(self.a,245,1)[0][0]
  mu,tau,F=integrate(t,self.a.X[245:248,0])
  for i,q in enumerate(self.a.X[245:248,0]):
   w=1-np.mean(abs(t.x-q),1)+22/len(t.y)
   np.testing.assert_allclose(np.average(t.d[:,:2],0,weights=w),[mu[i],tau[i]])
   assert abs(F[i]-np.maximum(mu[i]*t.d[:,0]/t.mu[0]-1,0).mean())<=1.e-12
 def test_peers(self):
  r=self.raw.copy()
  r.loc[(r.ticker==NAMES[7])&(r.date==pd.Timestamp(self.a.d[244])),'rv']*=1.e5
  b=panel(r)
  np.testing.assert_equal(b.p[:,7],self.a.p[:,7])
  assert b.z[245,7]!=self.a.z[245,7]
  assert b.p[245,2]!=self.a.p[245,2]
  ids=np.flatnonzero(b.sums[245]>0)
  assert abs(b.p[245,7]-b.z[245,ids[ids!=7]].mean())<1.e-12
 def test_span(self):
  data,ok=train(self.a,245,5)
  S=augment(self.a,data,'S');L=augment(self.a,data,'L')
  for s,l in zip(S,L):
   a=s.d-s.mu;b=l.d-l.mu
   np.testing.assert_allclose(a[:,2]-a[:,3],b[:,3],atol=1.e-12)
   np.testing.assert_allclose(a[:,2]*2+a[:,3]*3,b[:,2]*5-b[:,3]*3,atol=1.e-12)
 def test_time(self):
  f=features(self.a,245,self.ds,22)[0]
  np.testing.assert_equal(f[:,:,2],prev.features(self.a,245,self.ds,22)[0][:,:,12])
  np.testing.assert_equal(f[:,:,5],prior682.features(self.a,245,self.ds,22)[0][:,:,12])
 def test_symmetry(self):
  p,m=np.random.default_rng(625).dirichlet(np.ones(22),size=(2,7))
  g=state(p,m)
  np.testing.assert_allclose(state(m,p),g*[1,-1,-1],atol=1.e-14)
  np.testing.assert_allclose(state(p[:,::-1],m[:,::-1]),g*[1,-1,1],atol=1.e-14)
  np.testing.assert_allclose(state(p,p),np.tile([1,0,0],(7,1)),atol=1.e-14)
  v=sum(p[:,i]*m[:,j]*np.sign(j-i) for i in range(22) for j in range(22))
  np.testing.assert_allclose(g[:,1],v,atol=1.e-14)
  np.testing.assert_allclose(g[:,0],1-abs(p-m).sum(1),atol=1.e-14)
  np.testing.assert_equal(state(np.eye(22)[:1],np.eye(22)[-1:]),[[-1,1,0]])
 def test_eight(self):
  r=self.raw.copy()
  r.loc[r.ticker.isin(NAMES[9:]),'rv']=0
  a=panel(r)
  assert np.isfinite(a.g[22,0]).all()
  z=a.q[:22];d=z[:,:9]/z[:,:9].sum(0)
  np.testing.assert_allclose(a.g[22,0],state(d[:,:1].T,d[:,1:].mean(1)[None,:])[0])
  r.loc[r.ticker==NAMES[8],'rv']=0
  assert np.isnan(panel(r).g[22,0]).all()
 def test_scale(self):
  d,m,q=market681.panel(self.raw)
  q[:,5]*=23
  a=market681.prior(d,m,q)
  a.ok=self.a.ok
  np.testing.assert_allclose(self.a.g,profiles(a),atol=1.e-14)
 def test_full(self):
  import score686 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[];s.terms=[]
  ax=axis(self.raw)
  for h in H:
   mem=[]
   for start,stop,blk in [(150,235,'2015Q1'),(235,335,'2016')]:
    days=self.a.d[start:stop]
    X,g,u=check(self.raw,self.a,days,h)
    assert u
    fit=regress(mem,days[0])
    path=np.full((len(days),17,5),.0001)
    F,cl=forecasts(path,X,fit)
    if mem:
     for label in 'SVA':
      for k in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(label+k)]))>1.e-14
    else:
     assert (F==.0001).all()
     mem.append([pairs_for(ax,days,X,j,h,path[:,:,1]) for j in range(3)])
     with self.assertRaises(AssertionError):regress(mem,days[0])
    key=dict(branch='synthetic',block=blk)
    frame=self.raw[self.raw.date.isin(pd.to_datetime(days))]
    y=s.split(key,days,frame,ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
