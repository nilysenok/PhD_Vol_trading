from core627 import *
from test618 import Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  d=np.datetime64('2015-01-01')+np.arange(275)
  self.d=d;self.rng=r=np.random.default_rng(627)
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
  for P in [[(-1,0),(1,0),(1,1)],[(0,0),(2,0),(3,0)],[(1,0),(0,1),(-1,-1)],[(0,0)]*3]:
   self.assertEqual(hull(P)[0],(0,0))
  P=[(1,1),(3,3),(2,2)]
  self.assertEqual(hull(P)[0],(1,1))
  Q0=[(1,1),(1,-1),(2,0)]
  self.assertEqual(hull(Q0)[0],hull(Q0[:2]+Q0[:1])[0])
  eps=Q(1,2**220)
  self.assertEqual(hull([(eps,1),(eps,-1),(1,0)])[0],(eps,0))
 def test_exact(self):
  X=np.array([[.2,-.33],[-.3,.54],[.02,.64]])
  R=np.array([[1.,0.,.9],[3.1,.4,.5],[1e-20,2.,0.]])
  n=np.array([2,2,1])
  P=exact(X,R,n)
  for j in range(3):
   for k in range(2):
    self.assertEqual(P[j][k],sum(Q(x)*(Q(r)-1)/int(v) for x,r,v in zip(X[:,k],R[:,j],n)))
  self.assertEqual(exact(X[:0],R[:0],n[:0]),[(0,0)]*3)
 def test_ray(self):
  X=np.array([[1.,0.]]);R=np.array([[100.,120.,160.]])
  a=hull(exact(X,R,np.ones(1,int)))[0]
  b,s,g,d=ray(a,X,R,np.ones(1),True)
  self.assertEqual(b[0],-.5);self.assertEqual(g,0.)
  self.assertLess(max(d),0.)
  self.assertGreater(min(.5*R[0]-np.log1p(.5)),0.)
  self.assertEqual(ray(a,X,R,np.ones(1),False)[0][0],0.)
  R[:]=1.+2.**-50
  self.assertLess(ray(hull(exact(X,R,np.ones(1,int)))[0],X,R,np.ones(1),True)[0][0],0.)
  assert .5*0.02==.01
 def test_branch(self):
  import score627 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;frame=self.frame;ax=axis(frame);g=states(frame)
  for h in H:
   mem=[]
   for lo,hi,tag in [(90,180,'2015Q2'),(180,270,'2015')]:
    days=d[lo:hi]
    path=np.exp(self.rng.normal(size=(90,17,5))*.15)
    path[:,:,2]=1.01*path[:,:,1];path[:,:,4]=.99*path[:,:,1]
    X=signals(g,days)[0]
    beta=solve(mem,days[0],{},[],[])
    F=predict(path,X,beta)
    if mem:
     for label in 'VJD':
      for other in RULES[:5]+[label+j for j in 'MC']+[r+'R' for r in 'VJD' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
     for k in (0,32,89):
      cut=frame.date<days[k]
      changed=frame.copy();changed.loc[~cut,['rv','jump']]=[1e6,123.]
      for q in (changed,frame[cut]):
       z=states(q)
       ade=signals(z,days[:k+1])[0]
       np.testing.assert_array_equal(predict(path[:k+1],ade,beta),F[:k+1])
    else:
     mem.append(labels(ax,days,h,X,path))
     with self.assertRaises(AssertionError):solve(mem,days[-1],{},[],[])
     for j,r in enumerate(RULES[5:],5):
      np.testing.assert_array_equal(F[:,:,j],path[:,:,REF[r[1]]])
    key=dict(branch='synthetic',block=tag)
    Y=suite.split(key,days,frame[frame.date.isin(days)],ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
