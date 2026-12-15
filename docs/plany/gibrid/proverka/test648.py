from core648 import *
from test618 import Ordered,Marginals,Online
import unittest
class Tetrad(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(651)
  self.days=np.datetime64('2014-10-01')+np.arange(325)
  self.ax=[(self.days,np.exp(self.rng.normal(size=len(self.days)))) for i in NAMES]
 def test_factor(self):
  x=self.rng.normal(size=(17,2))
  c=np.outer(x[:,0],x[:,1]);np.fill_diagonal(c,999)
  assert abs(contract(c[:,:,None])[0]).max()<1.e-13
  c[3,6]+=.7
  assert abs(contract(c[:,:,None])[0][3,6,0])>.01
  z=np.zeros_like(c);z[1,2]=2
  assert not contract(z[:,:,None])[0].any()
 def test_loop(self):
  c=self.rng.normal(size=(17,17))
  R,D,H0,l=contract(c[:,:,None])
  z=self.rng.normal(size=(17,17,2));A,_,h,w=contract(z)
  for i,j in [(0,2),(4,7),(14,5)]:
   t=[c[k,a]*(c[i,j]*c[k,a]-c[i,a]*c[k,j]) for k in others(i,j) for a in others(i,j) if a!=k]
   np.testing.assert_allclose(R[i,j,0],fsum(t)/210/(l+H0[i,j]))
   W=[np.array([z[k,j,1],-z[k,j,0]]) for k in others(i,j)]
   np.testing.assert_allclose(A[i,j],sum([q*sum(z[i,j]*q) for q in W])/15/(w+h[i,j]))
 def test_proportional(self):
  z=self.rng.normal(size=(17,17,2));z[:,:,1]=z[:,:,0]*np.arange(17)
  assert np.max(abs(contract(z)[0]))<1.e-12
  z[2,5,0]+=1
  np.testing.assert_allclose(contract(z)[0][:,:,::-1],contract(z[:,:,::-1])[0],atol=1.e-14)
 def test_profile(self):
  z=self.rng.normal(size=(17,17,2));z[np.arange(17),np.arange(17)]=0
  x=self.rng.normal(size=(4,17,2))
  v,g=transform(z,x)
  assert (g[6]==16).all()
  y=x.copy();y[:,4]+=1
  u,_=transform(z,y)
  np.testing.assert_allclose(u[:,4,:4],v[:,4,:4],atol=1.e-12)
  t,info=transform(np.zeros_like(z),x)
  assert not info[6].any() and not t[:,:,:4].any()
 def test_axis(self):
  d=self.days
  import pandas as pd
  frame=pd.DataFrame([dict(date=t,ticker=n,rv=1.) for n in NAMES for t in d])
  ax=axis(frame);j=NAMES.index('IRAO')
  i=d.searchsorted(BAD)
  ax[j][1][i-22]=0;ax[j][1][i+1]=2.
  a=measures(ax,d)
  np.testing.assert_allclose(a[i+1,j],(2-21/22)/(2+21/22))
  assert np.isnan(a[i,j]) and a[i-22,j]==-1
  s,v,k=mature(d,a,ax,5,d[-1])
  assert i-5 not in s and i-4 in s and i in s and i+1 not in s and not k
  ax[2]=(np.delete(d,66),np.delete(ax[2][1],66))
  s,v,k=mature(d,measures(ax,d),ax,5,d[-1]);assert k==5
 def test_future(self):
  d=self.days
  q=check(d[144:168],self.ax,22)
  ax=[(t,np.where(t>=d[153],1.,y)) for t,y in self.ax]
  z=query(d[144:154],ax,22)
  np.testing.assert_array_equal(q[0][:10],z[0])
  for a,b in zip(q[3],z[3]):
   for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
 def test_chain(self):
  import score648 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X,*_=check(days,self.ax,h)
    fit=regress(mem,days[0])
    path=np.ones((len(days),17,5))
    F,cl=forecasts(path,X,fit)
    if mem:
     for label in 'SVA':
      for mode in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(label+mode)]))>1.e-10
    else:
     assert (F==1.).all()
     mem.append([pairs_for(self.ax,days,X,j,h,path[:,:,1]) for j in range(3)])
     with self.assertRaises(AssertionError):regress(mem,days[0])
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
