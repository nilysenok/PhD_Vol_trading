from core632 import *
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
  np.testing.assert_array_equal(x[:3,:,2:],0.)
  self.assertEqual(x[2,0,0],1)
  self.assertEqual(x[3,0,0],2)
  self.assertEqual(x[22,0,0],21)
  self.assertEqual(x[22,0,1],0)
  self.assertEqual(x[23,0,1],1)
  np.testing.assert_array_equal(stamp[23,0],self.d[[21,22,0,1]])
  self.assertTrue((x[:24,:,15:18]==0).all())
  np.testing.assert_array_equal(x[24,:,15:18],x[3,:,[3,6,9]].T)
  np.testing.assert_array_equal(x[44,:,15:18],x[23,:,[3,6,9]].T)
  self.assertEqual(len(set(tri[:,1])),len(tri))
  z={g:self.arr[g]*256 for g in (1,5)}
  scaled=[(ds,yy*256) for ds,yy in self.ax]
  np.testing.assert_array_equal(features(scaled,self.d,self.d,z)[0],x)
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
  import core631 as prev
  y=np.arange(1.,6.)
  for f,a in [(2.,4.),(4.,2.),(2.,2.)]:
   m,i,b,d,z,err=terms(y,y*0+f,y*0+a)
   assert (err<1.e-14).all()
   np.testing.assert_array_equal(b,(y>a).astype(int)-(y>f).astype(int))
   np.testing.assert_array_equal(np.sign(m),(y>max(f,a)).astype(int)-(y<min(f,a)).astype(int))
   if f==a:
    np.testing.assert_array_equal(i,0.)
    np.testing.assert_array_equal(b,0.)
    np.testing.assert_array_equal(m,z)
   else:np.testing.assert_array_equal(np.sign(i),np.sign(f-a))
  x=features(self.ax,self.d,self.d,self.arr)[0]
  prior=prev.features(self.ax,self.d,self.d,self.arr)[0]
  np.testing.assert_allclose(x[:,:,18:],prior[:,:,[3,13,9]],atol=1.e-14)
  with self.assertRaises(AssertionError):
   features(self.ax,self.d,self.d,{1:self.arr[1],5:self.arr[5][:-1]})
  d=self.d[:10]
  axis=[(d,np.full(10,2.)) for _ in range(17)]
  alt={k:np.ones((10,17,5)) for k in (1,5)}
  alt[1][:,1:9]=3;alt[5][:,9:]=3
  new=features(axis,d,d,alt)[0]
  self.assertEqual(new[3,0,9],1.)
  self.assertEqual(new[3,0,10],.75)
  alt[5][1],alt[1][1]=alt[1][1].copy(),alt[5][1].copy()
  self.assertEqual(features(axis,d,d,alt)[0][3,0,9],-1.)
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
  import score632 as suite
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
      for other in RULES[:6]+[label+j for j in 'LFEGWZ']+[r+'R' for r in 'MIB' if r!=label]:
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
