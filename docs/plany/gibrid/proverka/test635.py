from core635 import *
from test618 import Ordered,Marginals,Online
import pandas as pd
import unittest
def windows(ax,days,issues,issued):
 return features(ax,days,issues,issued,jump(ax))
def jump(ax):
 return [(ds,y,y*((ds.astype(int)*(i+1)+7*i)%31 < i+5)) for i,(ds,y) in enumerate(ax)]
class Queue(unittest.TestCase):
 def setUp(self):
  self.d=d=np.datetime64('2015-04-01')+np.arange(180)
  self.rng=r=np.random.default_rng(635)
  self.ax=[(d,np.exp(r.normal(size=len(d)))) for i in range(17)]
  self.arr={h:np.exp(.5*r.normal(size=(len(d),17,5))) for h in H}
 def test_timing(self):
  x,stamp,tri=windows(self.ax,self.d,self.d,self.arr)
  np.testing.assert_array_equal(x[:3,:,2:],0.)
  self.assertEqual(x[2,0,0],1)
  self.assertEqual(x[3,0,0],2)
  self.assertEqual(x[22,0,0],21)
  self.assertEqual(x[23,0,1],1)
  np.testing.assert_array_equal(stamp[23,0],self.d[[21,22,0,1]])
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
  y=np.ones((4,17));j=np.zeros_like(y);f=y.copy()
  j[0,1]=1;j[1,2:4]=.5;j[2,2:5]=[.5,.25,.25];j[3,3:5]=[.5,.25]
  y[0,0]=2; y[1,1]=17
  z=flags(y,j,f)
  assert z[0,0,0] and not z[0,1,0] and not z[2,0,0]
  np.testing.assert_array_equal(z[:,0,4],[1,0,0,1]);np.testing.assert_array_equal(z[:,:,3],np.roll(y>f,-1,axis=1))
  assert z[1,0,5] and not z[1,1,5]
  jp=j[:,::-1].copy()
  np.testing.assert_array_equal(concentration(jp),concentration(j)[:,::-1])
 def test_jump(self):
  d=self.d
  x=windows(self.ax,d,d,self.arr)[0]
  for q in (0.,.5,1.):
   rows=[(ds,y,q*y) for ds,y in self.ax]
   X=features(self.ax,d,d,self.arr,rows)[0]
   np.testing.assert_array_equal(X[3:,:,2:4],q>.5)
   s,v,i,b,Y,J,F=labels(self.ax,d,5,X,self.arr[5],rows)
   assert (v==s+5).all()
   np.testing.assert_array_equal(J,Y*q)
  wrong=jump(self.ax);wrong[1][2][80]=np.nan
  with self.assertRaises(AssertionError):labels(self.ax,d,5,x,self.arr[5],wrong)
  with self.assertRaises(AssertionError):features(self.ax,d,d,self.arr,[(ds+1,y,y) for ds,y in self.ax])
 def test_cells(self):
  d=self.d[:40];y=np.ones(len(d))
  for val in (0.,1.):
   sample=d,d+1,np.zeros(len(d),int),np.zeros((len(d),6),int),y,y*val,y
   p=[];n,co=solve([sample],d[-1]+2,{},p)
   assert n==40
   rows=[r for r in p if r['z']==1]
   assert all(r['mg']==0 and r['pg']==r['pi'] for r in rows)
   assert all(np.isclose(r['gm'],1.) and np.isclose(r['um'],1.) for r in p)
   assert all(r['ng']==val*40 for r in p if r['z']==0)
   x=windows(self.ax,self.d,self.d,self.arr)[0]
   _,pred=predict(self.arr[5],x,(n,co))
   np.testing.assert_allclose(pred[:,:,5:],np.broadcast_to(self.arr[5][:,:,1,None],pred[:,:,5:].shape),rtol=1.e-13)
   cells=[];scores=[]
   calibration(self.ax,self.d,5,x,self.arr[5],[(ds,u,u*val) for ds,u in self.ax],(n,co),{},cells,scores)
   assert len(cells)==102 and len(scores)==3
   assert all((s['events']==s['n']*val and np.isnan(s['e1g'])==(val==0)) for s in scores)
 def test_bound(self):
  a=solve([],self.d[0],{},[])
  x=windows(self.ax,self.d,self.d,self.arr)[0]
  base=self.arr[22]
  _,out=predict(base,x,a)
  np.testing.assert_array_equal(out[:,:,5:],np.broadcast_to(base[:,:,1,None],out[:,:,5:].shape))
  assert a[0]==0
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
  import score635 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;ax=self.ax
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,91,'2015Q2'),(91,180,'2015')]:
    days=d[lo:hi];path=self.arr[h][lo:hi]
    X=windows(ax,days,d,self.arr)[0]
    beta=solve(mem,days[0],{},[])
    X,F=predict(path,X,beta)
    if mem:
     for label in 'PIB':
      for other in RULES[:5]+[label+j for j in 'LEGUC']+[r+'R' for r in 'PIB' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10,(label,other,h))
    else:
     mem.append(labels(ax,days,h,X,path,jump(ax)))
     with self.assertRaises(AssertionError):solve(mem,days[-1],{},[])
     self.assertTrue((F[:,:,5:]==F[:,:,[1]]).all())
    key=dict(branch='synthetic',block=tag)
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(ax) for s,v in zip(ds,y) if s in days])
    Y=suite.split(key,days,frame,ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
