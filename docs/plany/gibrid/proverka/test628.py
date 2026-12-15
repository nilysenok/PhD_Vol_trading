from core628 import *
from test618 import Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  d=np.datetime64('2015-01-01')+np.arange(275)
  self.d=d;self.rng=r=np.random.default_rng(628)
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
  P=[(1,1),(-1,-1),(0,1)]
  self.assertEqual(hull(P)[0],(0,0))
  a,w=hull(expand(P));self.assertGreater(dot(a,a),0)
  V=[(-1,0),(1,0),(1,0)]
  self.assertEqual(hull(expand(V))[0],(0,0,0,0))
  for pts in [P,V,[(1,0)]*3,[(1,1),(3,3),(2,2)],[(1,0),(0,1),(-1,-1)]]:
   import core627
   self.assertEqual(hull(pts)[0],core627.hull(pts)[0])
  same=[(0,1)]*3
  self.assertEqual(dot(hull(expand(same))[0],hull(expand(same))[0]),Q(1,3))
 def test_step(self):
  X=np.eye(2);w=np.ones(2);r=np.array([[2.,0.,1.],[2.,0.,2.]])
  P=exact(X,r,np.ones(2,int));self.assertEqual(hull(P)[0],(0,0))
  a,_=hull(expand(P))
  d,A,t,c,loss=step(a,X,r,w,'R',True)
  self.assertLess(max(loss),0.);self.assertGreater(t,0)
  self.assertEqual(step(a,X,r,w,'R',False)[2],0.)
  self.assertEqual(step((Q(0),Q(0)),X,r,w,'G',True)[2],0.)
  h=step((Q(100),Q(0)),X,np.array([[101.],[1.]]),w,'S',True)
  self.assertEqual(h[2],.5)
 def test_maturity(self):
  days=self.d[90:180]
  X=signals(states(self.frame),days)[0]
  path={h:np.ones((len(days),17,5)) for h in H}
  ax=axis(self.frame)
  m=labels(ax,days,X,path)
  self.assertEqual(len(m[0]),(90-22)*17)
  ax[1][1][120]=np.nan
  new=labels(ax,days,X,path)
  self.assertEqual(len(new[0]),len(m[0])-3)
  with self.assertRaises(AssertionError):solve([new],days[-1],{},[],[])
  out=predict(path[22],X,solve([new],self.d[180],{},[],[])[22])
  self.assertEqual(out.shape,(90,17,20))
 def test_exact(self):
  X=np.array([[.2,-.33],[-.3,.54],[.02,.64]])
  R=np.array([[1.,0.,.9],[3.1,.4,.5],[1e-20,2.,0.]])
  n=np.array([2,2,1])
  P=exact(X,R,n)
  for j in range(3):
   for k in range(2):
    self.assertEqual(P[j][k],sum(Q(x)*(Q(r)-1)/int(v) for x,r,v in zip(X[:,k],R[:,j],n)))
  self.assertEqual(exact(X[:0],R[:0],n[:0]),[(0,0)]*3)
 def test_branch(self):
  import score628 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;frame=self.frame.copy()
  # Make ratios near one instead of lognormally inflated. Force personal
  # contrasts through lagged local corrections in the synthetic XP.
  frame['jump']/=frame['rv']
  frame['rv']=1.+.07*np.log(frame.rv)
  frame['jump']*=frame['rv']
  ax=axis(frame);g=states(frame);mem=[]
  for lo,hi,tag in [(90,180,'2015Q2'),(180,270,'2015')]:
   days=d[lo:hi];X=signals(g,days)[0]
   paths={h:np.exp(self.rng.normal(size=(90,17,5))*.15) for h in H}
   local=X[:,:,2::2]
   for j,h in enumerate(H):
    f=np.einsum('tij,j->ti',local,np.array([6.+j,.55+.1*j,8.+j]))
    paths[h][:,:,1]=np.exp(-f)
   beta=solve(mem,days[0],{},[],[])
   for h in H:
    path=paths[h];F=predict(path,X,beta[h])
    if mem:
     for label in 'VJD':
      for other in RULES[:5]+[label+j for j in 'CGMS']+[r+'R' for r in 'VJD' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10,(label,other,h))
     for k in (0,32,89):
      cut=frame.date<days[k]
      changed=frame.copy();changed.loc[~cut,['rv','jump']]=[1e6,123.]
      for q in (changed,frame[cut]):
       z=states(q)
       ade=signals(z,days[:k+1])[0]
       np.testing.assert_array_equal(predict(path[:k+1],ade,beta[h]),F[:k+1])
    else:
     self.assertTrue((F[:,:,5:]==path[:,:,[1]]).all())
    key=dict(branch='synthetic',block=tag)
    Y=suite.split(key,days,frame[frame.date.isin(days)],ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
   if not mem:mem.append(labels(ax,days,X,paths))
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()
