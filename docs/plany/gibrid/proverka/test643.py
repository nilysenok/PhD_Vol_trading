from core643 import *
from test642 import Clocks,Ordered,Marginals,Online
import unittest,itertools
class Distinct(unittest.TestCase):
 def setUp(self):
  u=Clocks();u.setUp();self.u=u
 def test_quartet(self):
  rng=np.random.default_rng(646)
  x,y=rng.normal(size=(2,17))
  idx=[0,1,2,4,8,12,13,16]
  den=np.sqrt(np.mean(x[idx]**2+y[idx]**2))
  for j in range(3):
   a=moment(x[None,:],y[None,:],np.isin(np.arange(17),idx)[None,:],j)
   def direct(ids):
    u,v,w,l=ids
    return (x[u]*x[v]*x[w]*x[l],x[u]*x[v]*x[w]*y[l],-x[u]*y[v]*y[w]*y[l])[j]/den**4
   q=list(itertools.permutations(idx,4))
   np.testing.assert_allclose(a[0,:2],[np.mean([direct(i) for i in q]),np.mean([direct(i)*(-1)**sum(i) for i in q])],atol=1.e-14)
 def test_sparse(self):
  v=np.full((2,17,51),np.nan)
  v[:,1:10,0]=2;v[0,1:10,1]=0;v[1,3:11,1]=0
  z,n=extras(v)
  assert n[1,0,0]==0 and n[0,0,0]==1
  assert abs(z[0,0,0]-1)<1.e-14
  z1,n1=extras(v[:,:,::-1])
  assert not n1[0,0].any()
 def test_units(self):
  r=self.u.R[:8]
  a,b=extras(r)
  rev=np.arange(17);rev[[2,6]]=rev[[6,2]]
  for re,ix in [(r*(-7),np.arange(17)),(r[:,rev],rev)]:
   x,y=extras(re)
   np.testing.assert_allclose(x,a[:,ix],atol=1.e-13)
   np.testing.assert_array_equal(y,b[:,ix])
 def test_blind(self):
  d=self.u.days
  X,u=query(d,d,self.u.R,self.u.data)
  for n in (1,41,95,217):
   q=self.u.R.copy();q[n-1:]=1.
   for ds,r in [(d,q),(d[:n-1],q[:n-1])]:
    old=records(ds,r,self.u.ax,d[n-1])
    y,v=query(d[:n],ds,r,old)
    np.testing.assert_array_equal(y,X[:n])
    np.testing.assert_array_equal(v,u[:n])
 def test_flat(self):
  d=self.u.days[:40];seq=[(d,d+1,np.ones((40,4)),np.ones(40)) for _ in NAMES]
  n,c,s,ds,*_=prepare([[seq]*3],0,0)
  assert (n==40).all() and (s==0).all() and not len(ds)
 def test_end_to_end(self):
  import score643 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[];slices=[]
   for start,stop,blk in [(10,100,'2015Q1'),(100,200,'2016')]:
    days=d[start:stop]
    fit=train(prefix(self.u.data,days[0]),mem,h,days[0])
    path=np.ones((len(days),17,5))
    X,_=query(days,d,self.u.R,self.u.data)
    theta=regress(slices,fit,days[0])
    F,prob,b,cl=forecasts(path,X,fit,theta)
    ref,base_p=core642.predict(path,X,fit)
    for j,t in enumerate('FPR'):
     np.testing.assert_array_equal(F[:,:,RULES.index(t+'C')],ref[:,:,RULES.index(t+'R')])
     np.testing.assert_array_equal(prob[t+'R'],base_p[t+'R'])
     if mem:
      for mode in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(t+'R')]-F[:,:,RULES.index(t+mode)]))>1.e-10
      p=prob[t+'R'];_,pi,_,_,mu,_=fit[t+'R']
      diff=p[:,:,1]*mu[:,1]*(1/(1+b[t+'R'])-1)/(pi*mu).sum(1)
      np.testing.assert_allclose(diff,F[:,:,RULES.index(t+'R')]-F[:,:,RULES.index(t+'C')],atol=1.e-13)
    if not mem:
     m=sample(self.u.ax,days,h,self.u.data,path[:,:,1]);mem.append(m)
     slices.append([rows_for(m,j,X,days) for j in range(3)])
     with self.assertRaises(AssertionError):regress(slices,fit,days[0])
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.u.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.u.ax,None,F,h)
    s.decompose(key,days,y,h,self.u.data,b,fit,F)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
