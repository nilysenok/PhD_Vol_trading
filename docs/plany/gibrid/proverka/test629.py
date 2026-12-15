from core629 import *
from test618 import Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  d=np.datetime64('2015-01-01')+np.arange(275)
  self.d=d;self.rng=r=np.random.default_rng(629)
  a=np.exp(r.normal(size=(len(d),17)))
  self.frame=pd.DataFrame(dict(date=np.repeat(d,17),ticker=np.tile(NAMES,len(d)),rv=a.ravel(),jump=(a*r.random(a.shape)).ravel()))
 def test_gap(self):
  x=self.frame;d=self.d
  x.loc[x.date==d[50],'rv']=0
  x.loc[x.date==d[55],'jump']=np.nan
  x.loc[x.date==d[60],'jump']=2*x.rv
  x=x.drop(17*65+2)
  a,u,e=signals(states(x),d[3:])
  for j in (20,21,22,51,52,53,56,57,61,62,66,67,68):
   np.testing.assert_array_equal(a[j-3],0.)
  for q in ['rv','jump']:x[q]*=2**10
  np.testing.assert_array_equal(a,signals(states(x),d[3:])[0])
  np.testing.assert_array_equal(a[:,:,1::2],np.roll(a,-1,axis=1)[:,:,1::2])
 def test_triangle(self):
  for P in [[(-1,0),(1,0)],[(1,0),(1,0),(0,0)],[(1,1),(-1,1),(0,-2),(3,2)]]:
   for extra in ([],[(1,5)],[(2,3),(-5,9)]):
    self.assertEqual(hull(P+extra)[0],(0,0))
  self.assertEqual(hull([(2,1)])[0],(2,1))
  self.assertEqual(hull([(2,2),(1,1),(3,3),(2,2)])[0],(1,1))
  self.assertEqual(hull([(1,-2),(1,4),(3,-5)])[0],(1,0))
 def test_groups(self):
  d=self.d[:5]
  np.testing.assert_array_equal(groups(d,'C'),[1,0,1,0,1])
  np.testing.assert_array_equal(groups(d,'R'),[0,0,1,1,1])
  np.testing.assert_array_equal(groups(self.d[:6],'R'),[0,0,0,1,1,1])
  self.assertEqual(len(np.unique(groups(self.d[[0,1,2,245]],'Q'))),2)
  self.assertEqual(hull([(1,0),(-1,0)])[0],(0,0))
  self.assertNotEqual(hull([(1,0),(2,0)])[0],(0,0))
 def test_exact(self):
  d=self.d[:27];idx=np.r_[0,np.arange(27)];n=np.bincount(idx)
  X=self.rng.uniform(-.5,.5,(28,2))
  y=self.rng.random(28);y[2]=0
  for t in 'RCQM':
   b,dist,A,step,rows=scenario(X,y,d,idx,n,t)
   gi=groups(d,t)
   for i,z in enumerate(rows):
    for j in (0,1):
     want=sum((Q(yy)-1)*Q(xx)/int(n[k]) for yy,xx,k in zip(y,X[:,j],idx) if gi[k]==i)
     self.assertEqual(Q(z['g'+str(j)]),want*Q(27,z['count']))
  _,_,_,t,_=scenario(np.ones((28,2))*.5,np.full(28,100.),d,idx,n,'M')
  self.assertEqual(t,.5)
 def test_zeros(self):
  empty=self.frame.copy()
  empty['rv']=0.
  x=signals(states(empty),self.d[3:])[0]
  np.testing.assert_array_equal(x,0.)
  for n in (0,1,21):
   d=self.d[:n];X=np.ones((n,7))
   records=[];cs=[]
   b=solve([(d,d+1,X,np.ones(n))],self.d[100],{},records,cs)
   self.assertEqual(len(cs),0)
   self.assertTrue(all(v['N']==n and v['step']==0 for v in records))
   self.assertFalse(any(np.any(v) for v in b.values()))
 def test_branch(self):
  import score629 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;frame=self.frame;ax=axis(frame);g=states(frame)
  for h in H:
   mem=[]
   for lo,hi,tag in [(0,90,'2015Q1'),(90,181,'2015Q2'),(181,273,'2015')]:
    days=d[lo:hi]
    path=np.exp(self.rng.normal(size=(len(days),17,5))*.15)
    X=signals(g,days)[0]
    beta=solve(mem,days[0],{},[],[])
    F=predict(path,X,beta)
    if len(mem)>1:
     for label in 'VJD':
      for other in RULES[:5]+[label+j for j in 'CMQ']+[r+'R' for r in 'VJD' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10,(label,other,h))
     for k in (0,32,len(days)-1):
      cut=frame.date<days[k]
      changed=frame.copy();changed.loc[~cut,['rv','jump']]=[1e6,123.]
      for q in (changed,frame[cut]):
       z=states(q)
       ade=signals(z,days[:k+1])[0]
       np.testing.assert_array_equal(predict(path[:k+1],ade,beta),F[:k+1])
    else:
     if mem:
      for t in 'VJD':np.testing.assert_array_equal(beta[t+'M'],beta[t+'Q'])
     else:self.assertTrue((F[:,:,5:]==F[:,:,[1]]).all())
     mem.append(labels(ax,days,h,X,path))
     with self.assertRaises(AssertionError):solve(mem,days[-1],{},[],[])
    key=dict(branch='synthetic',block=tag)
    Y=suite.split(key,days,frame[frame.date.isin(days)],ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
