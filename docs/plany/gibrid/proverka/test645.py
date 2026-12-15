from core645 import *
from test642 import Clocks,Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  u=Clocks();u.setUp();self.u=u
  u.R[10:20,0:3,2:5]=np.nan
  u.R[25:100:7,5:7,0]=np.nan
 def test_direct(self):
  r=self.u.R
  W,N=maps(r[:100]);z=signals(W,r[100:101])[0,0]
  sums=np.zeros((3,6,2))
  for k in range(25):
   ids=[i for i in range(1,17) if np.isfinite(r[100,i,2*k:2*k+2]).all()]
   assert z[k]==sum(2**i for i in ids)
   T=W[:,ids][:,:,ids];G,norm=project(T)
   for a in [2*k,2*k+1]:
    p=r[100,ids,a]
    sums[:,:,1]+=norm*fsum(p*p)
    for i in range(len(ids)):
     for j in range(len(ids)):
      v,w=p[i],p[j]
      sums[:,:,0]+=G[:,:,i,j]*np.array([v*w,abs(v*w),min(v,0)*min(w,0)-max(v,0)*max(w,0)])[:,None]
  np.testing.assert_allclose(z[26:].reshape(3,12)[:,:6],sums[:,:,0]/sums[:,:,1],atol=1.e-13)
 def test_project(self):
  x=np.arange(8);y=(x[:,None]+x).astype(float);np.fill_diagonal(y,0)
  assert np.max(abs(residual(y)))<1.e-13
  G,n=project(maps(self.u.R)[0][:,:8,:8]);np.testing.assert_allclose(n[:,0],n[:,1])
  g=G[0,0];v=x*0.;v[0]=1
  assert np.einsum('i,ij,j',v,g,v)==0
  v[1]=1;assert np.einsum('i,ij,j',v,g,v)==2*g[0,1]
  assert abs(np.einsum('i,ij,j',v+3,g,v+3)-2*g[0,1])<1.e-12
 def test_null(self):
  r=np.zeros((3,17,51));r[0,0]=np.nan;r[1,1]=np.nan
  W,N=maps(r)
  assert N[0,1]==51 and W[3,0,1]==1/3 and not W[:3].any()
  z=signals(W,r);assert not z[:,:,26:].any()
  assert z[0,5,0]!=z[1,5,0] and z[0,0,25]==25
 def test_blind(self):
  d=self.u.days;r=self.u.R
  x=check(d[110:150],d,r)
  for n in [110,136]:
   q=r.copy();q[n:]=4.
   y=query(d[110:n+1],d,q)
   np.testing.assert_array_equal(x[0][:n-109],y[0])
   np.testing.assert_array_equal(x[2],y[2])
 def test_single(self):
  d=self.u.days[:40];seq=[(d,d+1,np.ones((40,6)),np.ones(40)) for _ in NAMES]
  n,c,s,ds,*_=prepare([[seq]*3],0,0)
  assert (n==40).all() and (s==0).all() and not len(ds)
 def test_whole(self):
  import score645 as s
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
