from core652 import *
from test650 import Flow,Tetrad,Ordered,Marginals,Online,unittest,itertools
class Timed(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.demo=self.u.rng.normal(size=(4,4))/7
 def test_direct(self):
  A=self.demo
  x,y=self.u.rng.normal(size=(2,4));m=y>0
  z=shape(A,x[None,:],y[None,:],m[None,:])[0]
  for i in range(4):
   out=np.zeros(25)
   for a,b,c in itertools.product(range(4),repeat=3):
    wt=x[a]*A[b,a]*A[c,b]*A[i,c]
    if a==i:
     if b!=i and c!=i:
      out[12]+=wt*m[b];out[17]+=wt
     elif b==i and c!=i:out[23]+=wt*m[c]
     elif b!=i and c==i:out[24]+=wt*m[b]
    elif b==i:
     if c==i:out[21]+=wt
    elif c==i:out[0 if a==b else 22]+=wt
    elif a==b and b==c:out[0]+=wt
    elif b==a or b==c:out[22]+=wt
    elif c==a:out[11]+=wt
    else:out[6]+=wt
   self.assertAlmostEqual(out[23],out[24])
   for a,b in itertools.product(range(4),repeat=2):
    if a==i:continue
    wt=y[a]*A[b,a]*A[i,b]
    out[2 if b in [a,i] else 8]+=wt
    if b!=i:out[14]+=wt*m[a]
   cols=[0,2,6,8,11,12,14,17,21,22,23]
   np.testing.assert_allclose(z[i,cols],out[cols],atol=1.e-14)
 def test_rename(self):
  A=self.demo
  x,y=self.u.rng.normal(size=(2,4));m=y>0
  z=shape(A,x[None,:],y[None,:],m[None,:])[0]
  for i in range(4):
   p=[j for j in range(4) if j!=i]
   t=0.;s=0.;v=0.
   for r,j in enumerate(p):
    k=p[(r+1)%3]
    s+=x[j]*A[i,j]*A[k,k]*(A[k,k]+A[i,i])
    others=[k for k in p if k!=j]
    for b in p:
     t+=x[i]*A[i,b]*A[b,j]*m[k]*A[j,i]
    for b,a in [others,others[::-1]]:
     v+=x[j]*A[i,b]*A[b,a]*A[a,j]
   self.assertAlmostEqual(s,z[i,1]);self.assertAlmostEqual(t,z[i,13])
   # With two allowed intermediaries the left rotation exchanges them.
   self.assertAlmostEqual(v,z[i,6])
   w=sum(x[j]*A[i,a]*A[b,a]*A[a,j] for j,b,a in itertools.permutations(p))
   self.assertAlmostEqual(w,z[i,7])
 def test_return(self):
  A=np.zeros((4,4));A[0,1]=1;A[1,2]=1;A[2,1]=1
  X=np.ones((1,4));z=shape(A,X,X,X)
  assert z[0,0,6]==0 and z[0,0,11]==1
 def test_timing(self):
  d=self.u.days
  X,e,v,m=check(d[120:180],self.u.ax,22)
  assert m[0][-1]==d[118] and len(m[0])==96 and e[0]==d[118] and v[0]==d[119]
  new=query(d[120:180],[(ds,np.where(ds>=d[140],.1,y)) for ds,y in self.u.ax],22)
  np.testing.assert_array_equal(new[0][:21],X[:21])
  mod=query(d[120:180],[(ds,np.where(ds>=d[119],.1,y)) for ds,y in self.u.ax],22)
  for a,b in zip(m,mod[-1]):np.testing.assert_array_equal(a,b)
 def test_chain(self):
  import score652 as s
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
