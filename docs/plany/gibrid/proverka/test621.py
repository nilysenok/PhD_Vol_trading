from core621 import *
from test619 import Ordered,Marginals,Online,Open
import unittest
class Fix(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2015-01-01','2015-05-01',dtype='datetime64[D]')
  rng=np.random.default_rng(550)
  self.ax=[(self.d,np.exp(rng.normal(size=len(self.d)))) for i in range(17)]
  self.u=np.exp(.1*rng.normal(size=len(self.d)))
  self.a,self.b,self.c=np.exp(rng.normal(size=(3,len(self.d),17))*.4)
 def test_timing(self):
  d=self.d[:4];u=np.exp([0.,.1,.3,0.])
  q,v=fix(d[-1]+[1,2,10,11],d,u)
  np.testing.assert_array_equal(v[:,0,0],[0,1,1,0])
  np.testing.assert_allclose(v[1,0],[1,.3,-.3,.2,.2,.2,0],atol=1.e-15)
  np.testing.assert_allclose(fix(self.d,self.d,self.u)[1],fix(self.d,self.d,self.u*100)[1],atol=1.e-14)
  with self.assertRaises(ValueError):decode_fx(b'broken','not sha',2016)
 def test_future(self):
  X=fix(self.d,self.d,self.u)[1]
  for n in range(1,len(self.d)+1):
   for t,y in ((self.d[:n-1],self.u[:n-1]),(self.d,np.where(self.d>=self.d[n-1]-1,888.,self.u))):
    np.testing.assert_array_equal(X[:n],fix(self.d[:n],t,y)[1])
 def test_scale(self):
  X=np.column_stack([self.u,self.u**2,np.zeros(len(self.u))])
  s=scaled(X,np.ones(len(X)),True)
  self.assertEqual(s[2],0.)
  self.assertFalse(convert(np.ones_like(X),s)[:,2].any())
  b=np.array([.1,-.04,.23]);t=b*s
  np.testing.assert_allclose(convert(X,s)@t,X@b,atol=1.e-13)
  self.assertAlmostEqual(11*sum((t[:2]/s[:2])**2),11*sum(b[:2]**2))
  self.assertNotAlmostEqual(11*sum(t[:2]**2),11*sum(b[:2]**2))
 def test_zero(self):
  p=np.ones((len(self.d),17,5));p[:,:,2]=self.b
  X=model(p,fix(self.d,self.d,np.ones_like(self.u))[1])
  Y=examples(self.ax,self.d,5,X,p[:,:,4])
  with self.assertRaises(AssertionError):solve([Y],self.d[-1],{},[])
  beta=solve([Y],self.d[-1]+1,{},[])
  f=calibrated(p,X,beta)
  for s in 'VDR':
   np.testing.assert_allclose(f[:,:,RULES.index(s+'R')],f[:,:,RULES.index('A')])
   np.testing.assert_allclose(f[:,:,RULES.index(s+'U')],f[:,:,RULES.index('Z')])
  self.assertTrue((f[:5,:,5:]==1).all())
 def test_branch(self):
  import score621 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d
  for h in H:
   mem=[];state=Filter(h)
   for a,b,tag in [(0,60,'2015Q1'),(60,120,'2015')]:
    days=d[a:b]
    path=state.issue(self.ax,days,self.a[a:b],self.b[a:b],self.c[a:b])[0][:,:,[0,1,2,3,5]]
    X=model(path,fix(days,d,self.u)[1])
    beta=solve(mem,days[0],{},[])
    F=calibrated(path,X,beta)
    if mem:
     for label in 'VDR':
      for other in RULES[:7]+[label+j for j in 'UWFL']+[r+'R' for r in 'VDR' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
    else:mem.append(examples(self.ax,days,h,X,path[:,:,4]))
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.ax) for s,v in zip(ds,y) if s in days])
    meta=dict(branch='synthetic',block=tag)
    Y=suite.split(meta,days,frame,self.ax,None,F,h)
    suite.score(dict(**meta,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
