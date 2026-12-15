from core622 import *
from test621 import Ordered,Marginals,Online,Open,Fix
import unittest
class Load(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2015-01-01','2015-05-01',dtype='datetime64[D]')
  rng=np.random.default_rng(550)
  self.ax=[(self.d,np.exp(rng.normal(size=len(self.d)))) for i in range(17)]
  self.u=np.exp(.1*rng.normal(size=len(self.d)))
  self.a,self.b,self.c=np.exp(rng.normal(size=(3,len(self.d),17))*.4)
 def test_formula(self):
  r=np.linspace(0,6,301)
  np.testing.assert_array_equal(scorepart(r,'V')+scorepart(r,'R'),scorepart(r,'D'))
  z=.07
  err=r*(-np.expm1(-z))-z-((r-1)*z-.5*r*z**2)
  self.assertTrue((abs(err)<=r*z**3*np.exp(z)/6+1e-14).all())
  i=np.arange(17);ix=np.zeros(17,int);n=np.array([17])
  _,info,a=slope(i*.1,np.ones(17),i*.1+1,i,ix,n)
  self.assertGreater(np.ptp(a),0)
 def test_identical(self):
  for h in H:
   p=np.ones((len(self.d),17,5))
   x=model(p,fix(self.d,self.d,self.u)[1])
   mem=examples([self.ax[0]]*17,self.d,h,x,p[:,:,4])
   mu,sd,c=solve([mem],self.d[-1]+1,{},[],[],[])
   self.assertEqual(sd[0],0.)
   for key,a in c.items():
    if key not in ('A','G'):np.testing.assert_allclose(a,0.,atol=1.e-15)
   self.assertFalse(regressors(x+1,mu,sd)[:,:,0].any())
 def test_cold(self):
  p=np.ones((len(self.d),17,5));p[:,:,2]=self.b
  X=model(p,fix(self.d,self.d,self.u)[1])
  Y=examples(self.ax,self.d,5,X,p[:,:,4])
  with self.assertRaises(AssertionError):solve([Y],self.d[-1],{},[],[],[])
  for mem in [[],[tuple(a[:10] for a in Y)]]:
   beta=solve(mem,self.d[-1]+1,{},[],[],[])
   np.testing.assert_array_equal(calibrated(p,X,beta)[:,:,5:],1.)
 def test_branch(self):
  import score622 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d
  for h in H:
   mem=[];state=Filter(h)
   for a,b,tag in [(0,60,'2015Q1'),(60,120,'2015')]:
    days=d[a:b]
    path=state.issue(self.ax,days,self.a[a:b],self.b[a:b],self.c[a:b])[0][:,:,[0,1,2,3,5]]
    X=model(path,fix(days,d,self.u)[1])
    beta=solve(mem,days[0],{},[],[],[])
    F=calibrated(path,X,beta)
    if mem:
     for label in 'VDR':
      for other in RULES[:8]+[label+j for j in 'CLK']+[r+'R' for r in 'VDR' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
      idx=RULES.index(label+'C')
      np.testing.assert_allclose(np.roll(F[:,:,idx-1]/F[:,:,7],-1,axis=1),F[:,:,idx]/F[:,:,7])
     for k in (3,32,55):
      today=days[k];cut=fix(days[:k+1],d[d<today],self.u[d<today])[1]
      np.testing.assert_array_equal(F[:k+1],calibrated(path[:k+1],model(path[:k+1],cut),beta))
    else:mem.append(examples(self.ax,days,h,X,path[:,:,4]))
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for s,v in zip(ds,y) if s in days])
    meta=dict(branch='synthetic',block=tag)
    Y=suite.split(meta,days,frame,self.ax,None,F,h)
    suite.score(dict(**meta,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
