from core646 import *
from test642 import Clocks,Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  u=Clocks();u.setUp();self.u=u
  u.R[10:20,0:3,2:5]=np.nan
  u.R[25:100:7,5:7,0]=np.nan
  u.R[5:170:2,2,:3]=0.;u.R[8:110:3,2:4,0:4]=0.;u.R[::5,11,::3]=0.
 def test_direct(self):
  r=self.u.R
  W,N=maps(r[:100]);z=signals(W,r[100:101])[0,0]
  sums=np.zeros((3,6,2))
  for k in range(25):
   ids=[i for i in range(1,17) if np.isfinite(r[100,i,2*k:2*k+2]).all()]
   assert z[k]==sum(2**i for i in ids)
   T=W[:,ids][:,:,ids];G,norm=project(T)
   x,y=r[100,ids,2*k:2*k+2].T
   sums[:,:,1]+=norm*fsum(x*x+y*y)/2
   for i in range(len(ids)):
    for j in range(len(ids)):
     v,w=x[i],y[j]
     a=G[:,:,i,j]*np.array([v*w,abs(v*w),max(-v,0)*max(w,0)])[:,None]
     a[2,5]=G[2,5,i,j]*max(-y[i],0)*max(x[j],0)
     sums[:,:,0]+=a
  np.testing.assert_allclose(z[26:].reshape(3,12)[:,:6],sums[:,:,0]/sums[:,:,1],atol=1.e-13)
 def test_ols(self):
  for ids in [np.arange(10),np.arange(4,14)]:
   w=maps(self.u.R)[0][:,ids][:,:,ids]
   u,v=np.where(~np.eye(len(ids),dtype=bool))
   eye=np.eye(len(ids));A=np.column_stack([eye[u],eye[v]])
   b=w[:,u,v].T
   par=np.linalg.lstsq(A,b,rcond=None)[0]
   err=b-np.einsum('ij,jk->ik',A,par)
   E,F=split_graph(w)
   np.testing.assert_allclose((E+F)[:,u,v].T,err,atol=1.e-12)
   np.testing.assert_allclose(sum(split_graph(E+F)),E+F,atol=1.e-12)
 def test_gradient(self):
  x=np.arange(8);y=(x[:,None]-x).astype(float)
  assert np.max(abs(sum(split_graph(y))))<1.e-13
  m=np.zeros((8,8));m[0,1]=m[1,2]=m[2,0]=1.
  E,F=split_graph(m-m.T)
  np.testing.assert_array_equal(F,m-m.T);assert not E.any()
  E,F=split_graph(m+m.T)
  assert not F.any() and E.any()
 def test_exchange(self):
  W=maps(self.u.R)[0]
  G,n=project(W)
  p=self.u.R[111,:,:2].T
  a,b,c=[forms(G[None,...],pair[None,...])[0] for pair in [p,p[::-1],-p]]
  np.testing.assert_allclose(a[:2,3],b[:2,0])
  np.testing.assert_allclose(a[2,5],b[2,0])
  np.testing.assert_allclose(a[:2],c[:2])
  np.testing.assert_allclose(a[2,3],c[2,5])
  assert abs(a[2,5]-a[2,3])>1.e-10
  i,j=1,2
  x=np.eye(17)[i];y=np.eye(17)[j]
  v=G[0,0]
  assert x.dot(v.dot(x))==0. and x.dot(v.dot(y))==v[i,j]!=0.
  np.testing.assert_allclose((x+3).dot(v.dot(y-4)),v[i,j],atol=1.e-12)
 def test_sign(self):
  d=self.u.days[:40];seq=[(d,d+1,np.tile(np.arange(40)[:,None],(1,6)),np.ones(40)) for _ in NAMES]
  assert cosine([[seq]*3],0,1)>1.-1.e-12
  z=np.arange(40)-20.;w=np.ones_like(z);r=np.exp(z/2.)
  a=optimize(z,w,r)[0];b=optimize(-z,w,r)[0]
  np.testing.assert_array_equal(np.clip(z*10*a,-.5,.5),np.clip(-z*10*b,-.5,.5))
 def test_null(self):
  r=np.zeros((3,17,51));r[0,0]=np.nan;r[1,1]=np.nan
  W,N=maps(r)
  assert N[0,1]==25 and W[3,0,1]==0 and not W[:3].any()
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
  import score646 as s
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
