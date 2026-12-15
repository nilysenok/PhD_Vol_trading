from core650 import *
from test648 import Tetrad,Ordered,Marginals,Online
import unittest,itertools
def power(a,k):
 z=np.eye(len(a))
 for _ in range(k):z=np.einsum("ij,jk->ik",z,a)
 return z
class Flow(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.demo=self.u.rng.normal(size=(4,4))/7
 def test_direct(self):
  a=self.demo
  mean,p=paths(a,5)
  for m in range(1,6):
   z={name:np.zeros_like(a) for name in ['O','P','T','Ext']}
   for path in itertools.product(range(4),repeat=m+1):
    i=path[-1];j=path[0]
    wt=np.prod([a[y,x] for x,y in zip(path,path[1:])])
    if i==j:
     if any(k!=i for k in path):
      start=next(k for k in path if k!=i)
      z['T'][i,start]+=wt
    else:
     pos=path.index(i)
     tag='Ext' if any(k!=i for k in path[pos:]) else ('O' if all(k==j for k in path[:pos]) else 'P')
     z[tag][i,j]+=wt
   for name in z:np.testing.assert_allclose(z[name],p[name][m],atol=1.e-14)
  assert not p['Ext'][2].any() and p['Ext'][3].any()
 def test_integral(self):
  z,w=np.polynomial.legendre.leggauss(12)
  for n in [2,6,23]:
   integ=sum(t*power((1-p)*np.eye(4)+p*self.demo,n) for p,t in zip((z+1)/2,w/2))
   np.testing.assert_allclose(integ,paths(self.demo,n)[0]['A'],atol=1.e-14)
 def test_weak(self):
  for a in [np.zeros((4,4)),np.eye(4),np.eye(4)*1e-14]:
   assert not controls(a)[3]
   p=paths(a,6)[0]
   assert not any(p[k].any() for k in ['O','P','T','Ext'])
  u=self.u.rng.normal(size=(4,2));a=20*np.outer(*u.T)
  A,C,q,ok,_=controls(a);assert ok and q>1
  np.testing.assert_allclose(A,C,atol=1.e-14)
  assert paths(A,6)[0]['P'].any()
 def test_clocks(self):
  d=self.u.days
  x,y,p,info,flags=check(d[120:180],self.u.ax,22)
  assert len(info[0])==97
  change=[(ds,np.where(ds>=d[139],.1,z)) for ds,z in self.u.ax]
  other=query(d[120:140],change,22);np.testing.assert_array_equal(other[0],x[:20])
  z=measures(self.u.ax,d);z[56]=np.nan
  k=estimate(z[:120])[0]
  assert len(k)==95 and 55 not in k and 56 not in k
  np.testing.assert_array_equal(flags,z[119:179]>0)
 def test_swap(self):
  a=self.u.rng.normal(size=(17,17))/8
  q=paths(a,6)[0]
  Z=self.u.rng.normal(size=(10,17));mask=(Z>0).astype(float)
  x=apply((Z,mask),a,a,q,q)
  for i in range(17):
   sel=np.delete(np.arange(17),i)
   np.testing.assert_allclose(x[:,i,13],Z[:,i]*np.sum(np.roll(mask[:,sel],-1,axis=1)*q['T'][i,sel],axis=1),atol=1.e-14)
   Q=a[sel[:,None],sel];D0=np.diag(Q);b=a[i,sel]
   for j,l in enumerate(sel):
    ids=np.delete(np.arange(16),j);v=b.copy();v[ids]=b[np.roll(ids,-1)]
    direct=0.;indirect=0.
    for m in range(1,7):
     for t in range(m):
      direct+=a[i,i]**(m-1-t)*b[j]*D0[(j+1)%16]**t
      indirect+=a[i,i]**(m-1-t)*sum(v*(power(Q,t)-np.diag(D0**t))[:,j])
    np.testing.assert_allclose([direct/7,indirect/7],[q['LO'][i,l],q['LP'][i,l]],atol=1.e-14)
 def test_two(self):
  a=self.demo
  a[1,1]=-a[0,0]
  mean,p=paths(a,2)
  assert p['O'][2,0,1]==0.
  np.testing.assert_array_equal(mean['P'],mean['P2'])
  np.testing.assert_array_equal(mean['T'],mean['T2'])
 def test_chain(self):
  import score650 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X,*_=check(days,self.u.ax,h)
    fit=regress(mem,days[0])
    path=np.ones((len(days),17,5))
    F,cl=forecasts(path,X,fit)
    if mem:
     for label in 'SVA':
      for mode in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(label+mode)]))>1.e-10
    else:
     assert (F==1.).all()
     mem.append([pairs_for(self.u.ax,days,X,j,h,path[:,:,1]) for j in range(3)])
     with self.assertRaises(AssertionError):regress(mem,days[0])
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.u.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.u.ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
