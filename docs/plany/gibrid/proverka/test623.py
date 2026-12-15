from core623 import *
from test622 import Ordered,Marginals,Online,Open,Fix,Load
import unittest
class Stress(unittest.TestCase):
 def test_delete(self):
  np.testing.assert_array_equal(ids(11,True),[0]*5+[1]*5+[2])
  np.testing.assert_array_equal(ids(11,False),[0,1,2]*3+[0,1])
  v=np.zeros((17,3));v[0]=1;v[1]=-1
  np.testing.assert_array_equal(hull([v,-v]),0.)
  np.testing.assert_array_equal(hull([v,v*2]),v)
  x=np.zeros((5,2,17,3));x[1,0]=v
  np.testing.assert_array_equal(deletion(x,True),0.)
 def test_clip(self):
  x=np.array([0.,-4.,1.]);p=np.array([0.,2.,3.])
  np.testing.assert_array_equal(exposure(x,p),[0,-2,1])
  np.testing.assert_array_equal(exposure(x,p,True),[0,-2,.5])
 def test_groups(self):
  days=np.datetime64('2015-01-01')+np.arange(100)
  df=days[::3];u=np.exp(.1*np.arange(len(df)))
  d,x=fix(days,df,u)
  self.assertLess(len(np.unique(d)),len(days))
  for j in range(10,95):
   s=days[j];cut=df<=s-2
   for a,b in ((df[cut],u[cut]),(df,np.where(cut,u,999.))):
    now=fix(days[:j+1],a,b)
    np.testing.assert_array_equal(d[:j+1],now[0])
    np.testing.assert_array_equal(x[:j+1],now[1])
 def test_branch(self):
  import score623 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=np.datetime64('2015-01-01')+np.arange(170)
  rng=np.random.default_rng(625)
  ax=[(d,np.exp(rng.normal(size=len(d)))) for i in range(17)]
  fxdates=d[::2];u=np.exp(rng.normal(0.,.04,len(fxdates)))
  u[-20]=1.7
  a,b,c=np.exp(rng.normal(size=(3,len(d),17))*.4)
  for h in H:
   mem=[];state=Filter(h)
   for lo,hi,tag in [(0,90,'2015Q1'),(90,170,'2015')]:
    days=d[lo:hi]
    path=state.issue(ax,days,a[lo:hi],b[lo:hi],c[lo:hi])[0][:,:,[0,1,2,3,5]]
    X=model(path,fix(days,fxdates,u)[1])
    beta=solve(mem,days[0],{},[],[],[])
    extra=fit_extra(mem,beta,fxdates,u)
    F,out=predict(path,X,beta,extra)
    if mem:
     self.assertGreater(out,0)
     for label in 'TJE':
      for other in RULES[:9]+[label+j for j in 'CLK']+[r+'R' for r in 'TJE' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
     for k in (3,32,55):
      today=days[k];cut=fxdates<=today-2
      for dates,q in ((fxdates[cut],u[cut]),(fxdates,np.where(cut,u,999.))):
       x=model(path[:k+1],fix(days[:k+1],dates,q)[1])
       add=fit_extra(mem,beta,dates,q)
       np.testing.assert_array_equal(F[:k+1],predict(path[:k+1],x,beta,add)[0])
    else:
     mem.append(examples(ax,days,h,X,path[:,:,4]))
     self.assertTrue((F[:,:,8:]==F[:,:,[7]]).all())
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(ax) for s,v in zip(ds,y) if s in days])
    key=dict(branch='synthetic',block=tag)
    Y=suite.split(key,days,frame,ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
