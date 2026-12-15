from core630 import *
from test618 import Ordered,Marginals,Online
import pandas as pd
import unittest
class Queue(unittest.TestCase):
 def setUp(self):
  self.d=d=np.datetime64('2015-04-01')+np.arange(180)
  self.rng=r=np.random.default_rng(633)
  self.ax=[(d,np.exp(r.normal(size=len(d)))) for i in range(17)]
  self.arr={h:np.exp(.5*r.normal(size=(len(d),17,5))) for h in H}
 def test_timing(self):
  x,stamp,tri=features(self.ax,self.d,self.d,self.arr)
  np.testing.assert_array_equal(x[:6],0.)
  self.assertEqual(x[6,0,0],1)
  self.assertEqual(x[22,0,0],17)
  self.assertEqual(x[22,0,1],0)
  self.assertEqual(x[23,0,1],1)
  np.testing.assert_array_equal(stamp[23,0],self.d[[17,22,0,5]])
  self.assertTrue((x[:23,:,5:12:3]==0).all())
  np.testing.assert_array_equal(x[6,:,3:12:3]*2,x[6,:,12:])
  np.testing.assert_array_equal(features(self.ax,self.d[91:],self.d,self.arr)[0],x[91:])
 def test_missed(self):
  d=self.d
  self.ax[0][1][22]=0.
  x,st,t=features(self.ax,d,d,self.arr)
  self.assertEqual(x[23,0,1],1)
  self.assertFalse((t[:,1:]==d[22]).any())
  self.ax[1]=tuple(np.delete(v,12) for v in self.ax[1])
  x,st,t=features(self.ax,d,d,self.arr)
  self.assertEqual(x[23,1,1],0)
  self.assertEqual(x[23,0,1],1)
  self.assertFalse((t==d[12]).any())
  d=np.datetime64('2015-01-01')+np.arange(60)
  tri=pairs([(d,np.ones(len(d))) for i in range(17)],d,d[-1])
  self.assertFalse((tri[:,1:]==d[19]).any())
  self.assertIn(d[19],tri[:,0])
 def test_content(self):
  y=np.ones((1,17,2));y[:,1:9]=2.
  f=np.ones_like(y)
  u=content(y,f)
  self.assertAlmostEqual(u[0,0,2],1.)
  self.assertAlmostEqual(u[0,0,5],.75)
  self.assertAlmostEqual(u[0,0,0],1/6)
  self.assertAlmostEqual(u[0,0,1],0.)
  np.testing.assert_array_equal(u[:,:,3:5],np.roll(u[:,:,:2],-1,axis=1))
  np.testing.assert_array_equal(u,content(y*256,f*256))
 def test_bound(self):
  X=np.zeros((200,18));X[:,0]=1.
  self.assertEqual(fit(X,np.full(len(X),1e3),np.ones(len(X)),True)[3],.5)
  self.assertEqual(fit(X,np.ones(len(X)),np.ones(len(X)),True)[3],0.)
  b=solve([],self.d[0],{},[])
  self.assertFalse(any(np.any(v) for v in b.values()))
 def test_future(self):
  d=self.d
  x,stamp,tri=features(self.ax,d,d,self.arr)
  for n in (0,5,21,22,23,92,179):
   changed=[(ds,np.where(ds>=d[n],1.e3,y)) for ds,y in self.ax]
   q={k:np.where((d>=d[n])[:,None,None],1.e-5,z) for k,z in self.arr.items()}
   cut=[(ds[:n],y[:n]) for ds,y in self.ax]
   for ax,days,p in [(changed,d,q),(cut,d[:n],{k:z[:n] for k,z in self.arr.items()})]:
    a,s,t=features(ax,d[:n+1],days,p)
    np.testing.assert_array_equal(a,x[:n+1]);np.testing.assert_array_equal(s,stamp[:n+1])
 def test_branch(self):
  import score630 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;ax=self.ax
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=self.arr[h][lo:hi]
    X=features(ax,days,d,self.arr)[0]
    beta=solve(mem,days[0],{},[])
    F=predict(path,X,beta)
    if mem:
     for label in 'MIB':
      for other in RULES[:6]+[label+j for j in 'LFEG']+[r+'R' for r in 'MIB' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10,(label,other,h))
    else:
     mem.append(labels(ax,days,h,X,path))
     with self.assertRaises(AssertionError):solve(mem,days[-1],{},[])
     self.assertTrue((F[:,:,5:]==F[:,:,[1]]).all())
    key=dict(branch='synthetic',block=tag)
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(ax) for s,v in zip(ds,y) if s in days])
    Y=suite.split(key,days,frame,ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
