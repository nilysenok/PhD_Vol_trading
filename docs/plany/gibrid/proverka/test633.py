from core633 import *
from test618 import Ordered,Marginals,Online
import pandas as pd
import unittest
def windows(ax,days,issues,issued):
 return features(ax,days,issues,issued,[(ds,y,y*(i+1)/32) for i,(ds,y) in enumerate(ax)])
class Queue(unittest.TestCase):
 def setUp(self):
  self.d=d=np.datetime64('2015-04-01')+np.arange(180)
  self.rng=r=np.random.default_rng(633)
  self.ax=[(d,np.exp(r.normal(size=len(d)))) for i in range(17)]
  self.arr={h:np.exp(.5*r.normal(size=(len(d),17,5))) for h in H}
 def test_timing(self):
  x,stamp,tri=windows(self.ax,self.d,self.d,self.arr)
  np.testing.assert_array_equal(x[:3,:,2:],0.)
  self.assertEqual(x[2,0,0],1)
  self.assertEqual(x[3,0,0],2)
  self.assertEqual(x[22,0,0],21)
  self.assertEqual(x[22,0,1],0)
  self.assertEqual(x[23,0,1],1)
  np.testing.assert_array_equal(stamp[23,0],self.d[[21,22,0,1]])
  np.testing.assert_array_equal(x[3,:,9],0.)
  self.assertEqual(x.shape,(180,17,12))
  self.assertEqual(len(set(tri[:,1])),len(tri))
  z={1:self.arr[1]*256}
  scaled=[(ds,yy*256) for ds,yy in self.ax]
  np.testing.assert_array_equal(windows(scaled,self.d,self.d,z)[0],x)
  np.testing.assert_array_equal(windows(self.ax,self.d[91:],self.d,self.arr)[0],x[91:])
 def test_missed(self):
  d=self.d
  self.ax[0][1][22]=0.
  x,st,t=windows(self.ax,d,d,self.arr)
  self.assertEqual(x[23,0,1],1)
  self.assertFalse((t[:,1:]==d[22]).any())
  self.ax[1]=tuple(np.delete(v,12) for v in self.ax[1])
  x,st,t=windows(self.ax,d,d,self.arr)
  self.assertEqual(x[23,1,1],0)
  self.assertEqual(x[23,0,1],1)
  self.assertFalse((t==d[12]).any())
  d=np.datetime64('2015-01-01')+np.arange(60)
  tri=pairs([(d,np.ones(len(d))) for i in range(17)],d,d[-1])
  self.assertFalse((tri[:,1:]==d[19]).any())
  self.assertIn(d[19],tri[:,0])
 def test_content(self):
  import itertools
  a=self.rng.integers(0,2,size=(4,16)).astype(float)
  for shift in (False,True):
   c,t=temporal(a[None],shift)
   def pair(i,j):
    x=a[i];y=np.roll(a[j],-1) if shift else a[j]
    return 4*(x@y/16-x.mean()*y.mean())
   def adj(p):return sum(pair(i,j) for i,j in zip(p,p[1:]))/3
   self.assertAlmostEqual(c[0],adj(range(4)))
   self.assertAlmostEqual(t[0],np.mean([adj(p) for p in itertools.permutations(range(4))]))
   if shift:self.assertTrue(any(pair(i,j)!=pair(j,i) for i,j in itertools.combinations(range(4),2)))
 def test_jump(self):
  import core631
  base=core631.features(self.ax,self.d,self.d,self.arr)[0]
  for q in (0.,1.):
   x=features(self.ax,self.d,self.d,self.arr,[(d,y,q*y) for d,y in self.ax])[0]
   np.testing.assert_allclose(x[:,:,3],base[:,:,3],atol=1.e-14)
   np.testing.assert_allclose(x[:,:,6],q*base[:,:,13],atol=1.e-14)
   np.testing.assert_allclose(x[:,:,11],base[:,:,9],atol=1.e-14)
   np.testing.assert_array_equal(x[:,:,6],x[:,:,7])
  with self.assertRaises(AssertionError):
   features(self.ax,self.d,self.d,self.arr,[(d+1,y,y) for d,y in self.ax])
 def test_cells(self):
  s=np.repeat(self.d[:30],2)[:-1];x=self.rng.random((len(s),13))
  x[:,0]=2;x[:2,0]=21;x[:,-1]=np.arange(len(s))%2
  x[:,3]=.75
  groups=[];params=[]
  beta,n,means=solve([(s,s+1,x,1+x[:,-1])],self.d[-1],{},params,groups)
  assert n[0,21]==1 and n[3,21]==0
  np.testing.assert_array_equal(means[0,21],x[0,3:12])
  np.testing.assert_allclose(means[0,2],(x[2:-1:2,3:12].sum(0)+2*x[-1,3:12])/30)
  for rule in ['MR','JR','BR','MU','MC']:
   assert np.linalg.norm(beta[rule])<1e-14
 def test_bound(self):
  X=np.zeros((200,18));X[:,0]=1.
  self.assertEqual(fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3],.5)
  self.assertEqual(fit(X,np.ones(len(X)),np.ones(len(X)),True)[3],0.)
  b,_,_=solve([],self.d[0],{},[],[])
  self.assertFalse(any(np.any(v) for v in b.values()))
 def test_future(self):
  d=self.d
  x,stamp,tri=windows(self.ax,d,d,self.arr)
  for n in (0,5,21,22,23,92,179):
   changed=[(ds,np.where(ds>=d[n],1.e3,y)) for ds,y in self.ax]
   q={k:np.where((d>=d[n])[:,None,None],1.e-5,z) for k,z in self.arr.items()}
   cut=[(ds[:n],y[:n]) for ds,y in self.ax]
   for ax,days,p in [(changed,d,q),(cut,d[:n],{k:z[:n] for k,z in self.arr.items()})]:
    a,s,t=windows(ax,d[:n+1],days,p)
    np.testing.assert_array_equal(a,x[:n+1]);np.testing.assert_array_equal(s,stamp[:n+1])
 def test_branch(self):
  import score633 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;ax=self.ax
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=self.arr[h][lo:hi]
    X=windows(ax,days,d,self.arr)[0]
    beta=solve(mem,days[0],{},[],[])
    X,F=predict(path,X,beta)
    if mem:
     for label in 'MJB':
      for other in RULES[:5]+[label+j for j in 'LEGUC']+[r+'R' for r in 'MJB' if r!=label]:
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
