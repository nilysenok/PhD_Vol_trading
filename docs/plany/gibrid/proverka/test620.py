from core620 import *
from test619 import Ordered,Marginals,Online,Open
import unittest
class Donors(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2015-01-01','2015-05-01',dtype='datetime64[D]')
  rng=np.random.default_rng(550)
  self.ax=[(self.d,np.exp(rng.normal(size=len(self.d)))) for i in range(17)]
  self.issues={}
  for h in H:
   a,b,c=np.exp(rng.normal(size=(3,len(self.d),17))*.4)
   self.issues[h]=Filter(h).issue(self.ax,self.d,a,b,c)[0][:,:,[0,1,2,3,5]]
 def test_theory(self):
  z=np.arange(1.,35.).reshape(2,17);b=np.sin(z)
  m,i,r=decomposition(z,b).transpose(2,0,1)
  np.testing.assert_allclose((m+i).mean(1),((z-1)*b).mean(1))
  np.testing.assert_allclose(i,decomposition(z+5,b+9)[:,:,1],atol=1.e-13)
  np.testing.assert_allclose(5*i,decomposition(5*z,b)[:,:,1])
  np.testing.assert_allclose(r,decomposition(5*z,b)[:,:,2])
  self.assertFalse(decomposition(np.ones_like(z),b).any())
 def test_times(self):
  d=self.d
  for h in H:
   g1,g2=[g for g in H if g!=h]
   x=refs(events(self.ax,d),d,h)
   self.assertTrue(np.isnat(x[:g2+1,0]).all())
   np.testing.assert_array_equal(x[g2+1,:3],d[[0,g1,g2]])
   self.assertTrue(np.isnat(x[g2+1,3]))
   np.testing.assert_array_equal(x[g2+2,3:5],d[[0,g2]])
   self.assertEqual(x[h+1,5],d[0])
   self.assertEqual(x[60,0],d[59-g2])
 def test_bad(self):
  i=NAMES.index('IRAO')
  self.ax[i][1][19]=np.nan
  self.ax[0][1][55]=0.
  self.ax[1]=tuple(np.delete(a,85) for a in self.ax[1])
  m=events(self.ax,self.d)
  for g in H:
   for j in [19,55]:self.assertNotIn(self.d[j],m[g].values())
   for j in [84,85]:self.assertNotIn(self.d[j],m[g])
   self.assertIn(self.d[86],m[g])
 def test_prefix(self):
  d=self.d
  for h in H:
   st=refs(events(self.ax,d),d,h)
   a=pressure(self.ax,d,h,st,d,self.issues)
   for n in (1,7,23,24,61,len(d)):
    for alt in [[(ds[:n-1],y[:n-1]) for ds,y in self.ax],[(ds,np.where(ds>=d[n-1],888.,y)) for ds,y in self.ax]]:
     t=refs(events(alt,d[:n]),d[:n],h)
     np.testing.assert_array_equal(t,st[:n])
     z=pressure(alt,d[:n],h,t,d[:n-1],{g:self.issues[g][:n-1] for g in H})
     np.testing.assert_array_equal(z,a[:n])
 def test_branch(self):
  import score620 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  import pandas as pd
  d=self.d
  for h in H:
   mem=[]
   for a,b,tag in [(0,60,'2015Q1'),(60,120,'2015')]:
    days=d[a:b]
    path=self.issues[h][a:b]
    st=refs(events(self.ax,d[:b]),days,h)
    z=pressure(self.ax,days,h,st,d,self.issues)
    X=model(path,z)
    beta=solve(mem,days[0],{},[])
    F=calibrated(path,X,beta)
    if mem:
     for label in 'MIR':
      for other in RULES[:5]+[label+'K',label+'C']+[r+'R' for r in 'MIR' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
    else:mem.append(examples(self.ax,days,h,X,path[:,:,4]))
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for s,v in zip(ds,y) if s in days])
    meta=dict(branch='synthetic',block=tag)
    Y=suite.split(meta,days,frame,self.ax,None,F,h)
    suite.score(dict(**meta,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
