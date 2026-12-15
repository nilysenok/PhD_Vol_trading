from core619 import *
from test618 import Ordered,Marginals,Online
import unittest
class Open(unittest.TestCase):
 def setUp(self):
  self.days=np.arange('2014-01-01','2015-04-01',dtype='datetime64[D]')
  self.d=self.days[-90:];rng=np.random.default_rng(42)
  y=np.exp(rng.normal(-7,1.,size=(17,len(self.days))))
  y[2,-45]=0.;y[3,-60]=np.nan
  self.ax=[(self.days,y0) for y0 in y]
  self.ax[0]=(np.delete(self.days,-72),np.delete(y[0],-72))
  self.ver=replay(self.ax,self.d[0])
  self.p=signals(self.ax,self.d[0],self.d)
  self.b=rng.normal(.03,.25,(90,17))
 def path(self,h):
  m=H.index(h);x=self.p[1][:,:,m];B=self.p[2]
  f=Filter(h).issue(self.ax,self.d,B,x,x*np.exp(self.b))[0]
  return f[:,:,[0,1,2,3,5]]
 def test_index(self):
  for h in H:
   path=self.path(h);A,n=openings(self.ax,self.d,path,h,self.ver)
   for i in (0,1,2):
    ds=self.ax[i][0];past=ds[ds>=self.d[0]];tot=0
    for z,s in enumerate(self.d):
     old=past[past<s][-h:]
     tot+=len(old);expected=np.zeros(3)
     for k,j in enumerate(old,h+1-len(old)):
      a=self.d.searchsorted(j)
      st=self.ver[1][ds.searchsorted(s)-self.ver[0][i],:,i];v=self.ver[2][i]
      xs=np.array([path[a,i,1],np.exp(logf(st,v,k)),np.exp(logf(st,v,k+1))])
      expected+=self.b[a,i]*(xs/path[a,i,4]-1)
     np.testing.assert_allclose(A[z,i],expected,atol=1.e-13)
    self.assertEqual(n[i],tot)
 def test_future(self):
  for h in H:
   p=self.path(h);a,_=openings(self.ax,self.d,p,h,self.ver)
   for n in (1,9,65,90):
    s=self.d[n-1]
    for ax in [[(d[d<s],y[d<s]) for d,y in self.ax],[(d,np.where(d>=s,25.,y)) for d,y in self.ax]]:
     aa,_=openings(ax,self.d[:n],p[:n],h,replay(ax,self.d[0]))
     np.testing.assert_array_equal(aa,a[:n])
   p[:,:,2]=p[:,:,1]
   a,_=openings(self.ax,self.d,p,h,self.ver)
   self.assertFalse(a.any())
 def test_linear(self):
  for y in (0.,.11,4.):
   b=.71;p=np.arange(17)/16;f=np.exp(b*p)
   np.testing.assert_allclose(np.diff(linear(y,b,f,p),axis=1)[:,0],b*(y/f-1))
 def test_label(self):
  p=self.path(5);a,_=openings(self.ax,self.d,p,5,self.ver)
  t=examples(self.ax,self.d,5,model(p,a),p[:,:,4])
  self.assertEqual(len(t[0]),17*85-2)
  self.assertEqual(sum(t[3]==0.),1)
  with self.assertRaises(AssertionError):solve([t],self.d[-1],{},[])
  self.assertTrue(np.all(solve([],self.d[0],{},[])==0))
 def test_contrasts(self):
  import score619 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  import pandas as pd
  for h in H:
   mem=[];state=Filter(h)
   for d,tag in [(self.d[:45],'2015Q1'),(self.d[45:],'2015')]:
    p=signals(self.ax,d[0],d);x=p[1][:,:,H.index(h)]
    path=state.issue(self.ax,d,p[2],x,x*np.exp(self.b[self.d.searchsorted(d)]))[0][:,:,[0,1,2,3,5]]
    A,_=openings(self.ax,d,path,h,replay(self.ax,d[0]))
    self.assertFalse(A[0].any())
    X=model(path,A)
    params=[];b=solve(mem,d[0],{},params)
    F=calibrated(path,X,b)
    if mem:
     for label in 'QNS':
      for other in RULES[:6]+[label+'K',label+'C']+[r+'R' for r in 'QNS' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-13)
    else:mem.append(examples(self.ax,d,h,X,path[:,:,4]))
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for s,v in zip(ds,y) if s in d])
    meta=dict(branch='synthetic',block=tag)
    Y=suite.split(meta,d,frame,self.ax,None,F,h)
    suite.score(dict(**meta,h=h),Y,F,p[3],d)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
