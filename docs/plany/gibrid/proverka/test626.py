from core626 import *
from test618 import Ordered,Marginals,Online
import unittest
class Graph(unittest.TestCase):
 def setUp(self):
  d=np.datetime64('2015-01-01')+np.arange(275)
  self.d=d;self.rng=r=np.random.default_rng(627)
  a=np.exp(r.normal(size=(len(d),17)))
  self.frame=pd.DataFrame(dict(date=np.repeat(d,17),ticker=np.tile(NAMES,len(d)),rv=a.ravel(),jump=(a*r.random(a.shape)).ravel()))
 def test_gap(self):
  d=self.d;x=self.frame
  x.loc[x.date==d[50],'rv']=0
  x.loc[x.date==d[55],'jump']=np.nan
  x=x.drop(17*65+2)
  g=states(x);valid=g[2]
  assert not valid[[19,20,50,51,55,65,66]].any() and valid[[56,67]].all()
  for h in H:
   n=sum(valid[i] and valid[i+h+1] and not i<=65<=i+h+1 for i in range(149-h))
   assert graph(g,d[150],h)[1]==n
 def test_weights(self):
  g=states(self.frame);net=graph(g,self.d[125],5)
  X,u,e=features(g,self.d[125:127],net)
  for i in range(17):
   js=[j for j in range(17) if i!=j]
   for k,a in enumerate((g[3][124],g[4][124],(g[3][124]-g[3][124,i])**2)):
    w=net[0][k,i]
    assert w[i]==0 and np.all(w[js]>0)
    self.assertAlmostEqual(X[0,i,k+3]+X[0,i,6+3*k],fsum(a*w))
    self.assertAlmostEqual(X[0,i,k+3]+X[0,i,7+3*k],fsum(a[js[1:]+js[:1]]*w[js]))
    self.assertAlmostEqual(fsum(w*w),fsum(np.roll(w[js],1)**2))
  for col in ['rv','jump']:self.frame[col]*=2**10
  new=states(self.frame)
  np.testing.assert_array_equal(features(new,self.d[125:127],graph(new,self.d[125],5))[0],X)
 def test_zeros(self):
  self.frame['rv']=1.;self.frame['jump']=0.
  x=states(self.frame)
  for h in H:
   net=graph(x,self.d[160],h)
   np.testing.assert_array_equal(net[0],np.broadcast_to((1-np.eye(17))/16,net[0].shape))
   np.testing.assert_array_equal(features(x,self.d[-5:],net)[0][:,:,1:],0.)
   np.testing.assert_array_equal(features(x,self.d[-5:],graph(x,self.d[12],h))[0],0.)
 def test_branch(self):
  import score626 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  d=self.d;frame=self.frame;ax=axis(frame);g=states(frame)
  a,b,c=np.exp(self.rng.normal(size=(3,len(d),17))*.4)
  for h in H:
   mem=[];state=Filter(h)
   for lo,hi,tag in [(90,180,'2015Q2'),(180,270,'2015')]:
    days=d[lo:hi]
    path=state.issue(ax,days,a[lo:hi],b[lo:hi],c[lo:hi])[0][:,:,[0,1,2,3,5]]
    net=graph(g,days[0],h)
    X=model(path,features(g,days,net)[0])
    beta=solve(mem,days[0],{},[])
    F=predict(path,X,beta)
    if mem:
     for label in 'LJC':
      for other in RULES[:5]+[label+j for j in 'CEK']+[r+'R' for r in 'LJC' if r!=label]:
       self.assertGreater(np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(other)])),1.e-10)
     for k in (0,32,89):
      cut=frame.date<days[k]
      changed=frame.copy();changed.loc[~cut,['rv','jump']]=[1e6,123.]
      for q in (changed,frame[cut]):
       z=states(q);short=graph(z,days[0],h)
       np.testing.assert_array_equal(short[0],net[0])
       ade=features(z,days[:k+1],short)[0]
       np.testing.assert_array_equal(predict(path[:k+1],model(path[:k+1],ade),beta),F[:k+1])
    else:
     mem.append(examples(ax,days,h,X,path[:,:,1]))
     self.assertTrue((F[:,:,5:]==F[:,:,[1]]).all())
    key=dict(branch='synthetic',block=tag)
    Y=suite.split(key,days,frame[frame.date.isin(days)],ax,None,F,h)
    suite.score(dict(**key,h=h),Y,F,np.zeros_like(Y),days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
 def test_project(self):
  I=np.eye(17);ones=np.ones(17);u=I[0]-I[1];t=I[2]-I[3]
  V=np.column_stack([ones,u,ones,-3*u,ones+u])
  Z=np.column_stack([ones,2*ones+3*u,t,1e-14*t])
  rank,a,x,k=project(V,Z)
  self.assertEqual(rank,2)
  np.testing.assert_array_equal(k,[True,False,False,True])
  np.testing.assert_allclose(x[:,[0,1,3]],0.,atol=1.e-14)
  np.testing.assert_allclose(x[:,2],t/np.sqrt(2.),atol=1.e-14)
  for size,n in [(1.e-11,1),(1.e-10,1),(1.01e-10,2)]:
   self.assertEqual(len(orth(np.column_stack([I[0],size*I[1]]))),n)
 def test_objective(self):
  x=np.ones(100);w=x.copy()
  self.assertEqual(root(x,w,3*x),(-.5,0.))
  self.assertEqual(root(x,w,0*x),(.5,0.))
  self.assertEqual(root(x,w,x),(0.,0.))
  self.assertEqual(root(x,w,3*x,False),(0.,0.))
  y=self.rng.uniform(.1,10.,len(x));t=self.rng.uniform(-1.,1.,len(x))
  for b in (-.5,.1,.5):
   z=y*(1+b*t)
   np.testing.assert_allclose(z-np.log(z)-y+np.log(y),y*b*t-np.log1p(b*t),atol=5.e-15)
 def test_stability(self):
  v=self.d[[0,0,1,2]]
  for amounts,expected in [([1,1,-1,.1],False),([-1,-1,-1,.1],True),([1,1,.5,.5],True),([1,-1,1.e-10,1],False),([0,0,0,0],False)]:
   self.assertEqual(stability(v,np.array(amounts))[-1],expected)
 def test_maturity(self):
  days=self.d
  x=np.ones((30,13))
  with self.assertRaises(AssertionError):
   solve([(days[:30],days[1:31],x,np.ones(30))],days[30],{},[])
  np.testing.assert_array_equal(solve([],days[30],{},[]),0.)
if __name__=='__main__':unittest.main()
