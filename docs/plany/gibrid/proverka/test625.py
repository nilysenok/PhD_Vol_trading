from core625 import *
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
  import score625 as suite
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
    beta=solve(mem,days[0],{},[],[],net[0],[])
    F=predict(path,X,beta)
    if mem:
     for label in 'LJC':
      for other in RULES[:7]+[label+j for j in 'IOCMD']+[r+'R' for r in 'LJC' if r!=label]:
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
 def test_math(self):
  W=graph(states(self.frame),self.d[200],5)[0][0]
  H=np.linspace(0,320,17);S=self.rng.normal(size=17);S[0]=0
  b=transfer(S,H,W)
  for i,js in enumerate(DONORS):
   pi=fsum(W[i,k]*b[k,0] for k in js)
   q=fsum(W[k,i]*b[k,0] for k in js)/fsum(W[:,i])
   pc=fsum(W[i,k]*b[js[(j+1)%16],0] for j,k in enumerate(js))
   for j,p in ((0,0.),(2,pi),(3,pc),(4,fsum(b[js,0])/16),(5,q)):
    self.assertAlmostEqual((22+H[i])*b[i,j]-22*p,S[i])
   self.assertAlmostEqual(fsum(S),b[i,1]*(22+fsum(H)))
   self.assertAlmostEqual(fsum(W[i]**2),fsum(np.roll(W[i,js],1)**2))
  self.assertAlmostEqual(b[0,2],fsum(W[0]*b[:,0]))
  self.assertNotAlmostEqual(b[0,2],fsum(W[0]*b[:,2]))
  H[1]=1.e15
  c=transfer(S,H,W)
  self.assertLess(abs(c[1,2]-c[1,0]),1.e-13)
 def test_inactive(self):
  d=self.d[:40]
  x=np.ones((40,17));r=np.linspace(1.,2.,40)
  beta=solve([(d,d+1,x,r)],self.d[60],{},[],[],graph(states(self.frame),self.d[60],1)[0],[])
  np.testing.assert_array_equal(beta[1],0.)
  for t in 'LJC':np.testing.assert_array_equal(beta[2][t],0.)
 def test_identity(self):
  d=self.d;data=states(self.frame);ax=axis(self.frame)
  net=graph(data,d[80],5)
  path=np.exp(self.rng.normal(size=(80,17,5)))
  x=model(path,features(data,d[80:160],net)[0])
  mem=[examples(ax,d[80:160],5,x,path[:,:,1])]
  g=graph(data,d[160],5)
  beta=solve(mem,d[160],{},[],[],g[0],[])
  days=d[160:240]
  original=predict(path,model(path,features(data,days,g)[0]),beta)
  changed=self.frame.copy()
  select=(changed.date>=days[0])&(changed.ticker!=NAMES[2])
  changed.loc[select,['rv','jump']]=[1e2,50.]
  z=model(path,features(states(changed),days,g)[0])
  np.testing.assert_array_equal(original[:,2,7:],predict(path,z,beta)[:,2,7:])
if __name__=='__main__':unittest.main()
