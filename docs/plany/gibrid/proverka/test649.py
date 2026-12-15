from core649 import *
from test646 import Graph as Directed,Clocks,Ordered,Marginals,Online
import unittest
class Mask(unittest.TestCase):
 def setUp(self):
  u=Clocks();u.setUp();self.u=u
  u.R[10:20,0:3,2:5]=np.nan
  u.R[25:100:7,5:7,0]=np.nan
  u.R[5:170:2,2,:3]=0.;u.R[8:110:3,2:4]=0.;u.R[::5,11,::3]=0.
 def test_direct(self):
  r=self.u.R
  W,N=maps(r[:100]);r[100,[1,5,11],::3]=np.nan
  z=signals(W,r[100:101],r[99:100])[0]
  q=transforms(r[100:101])[0]
  m=np.isfinite(r[99])&(r[99]!=0)
  for i in [0,5,16]:
   cnt=0;d=np.zeros(4);out=np.zeros((3,6))
   for k in range(0,50,2):
    ids=[j for j in range(17) if np.isfinite(r[100,j,k:k+2]).all()]
    if len(ids)<9 or i not in ids:continue
    cnt+=1;other=[j for j in ids if j!=i]
    x=q[:,k]-q[ids,k].mean(0);y=q[:,k+1]-q[ids,k+1].mean(0)
    for j,nextj in zip(other,other[1:]+other[:1]):
     P=x[j]*y[i];Q=x[i]*y[j];a=m[j,k]*m[i,k+1];b=m[i,k]*m[j,k+1]
     d+=[1,a,b,a*b]
     out+=np.stack([W[:,i,j]*(P-Q),W[:,i,nextj]*(P-Q),W[:,i,j]*a*b*(P-Q),W[:,i,j]*(a*P-b*Q),W[:,i,j]*(b*P-a*Q),W[:,i,j]*(P+Q)],axis=1)
   np.testing.assert_array_equal(z[i,:5],[cnt,*d])
   np.testing.assert_allclose(z[i,5:23].reshape(3,6),out/d[0],atol=1.e-13)
 def test_equal(self):
  W=np.ones((3,17,17));r=self.u.R[98:101]
  y=signals(W,r,r)
  np.testing.assert_allclose(y[:,:,5:23:6],0,atol=1.e-13)
 def test_masks(self):
  r=self.u.R[5:12].copy();w,_=maps(self.u.R[:4])
  p=self.u.R[21:28].copy();b=p.copy()
  b[:,:,:50:2]=p[:,:,1:50:2];b[:,:,1:50:2]=p[:,:,:50:2]
  left=signals(w,r,p);right=signals(w,r,b)
  for x,y in [(2,3),(3,2),(4,4),(7,7),(8,9),(9,8)]:
   if x<5:np.testing.assert_array_equal(left[:,:,x],right[:,:,y])
   else:np.testing.assert_array_equal(left[:,:,x:23:6],right[:,:,y:23:6])
  p[:]=0;none=signals(w,r,p);p[:]=np.nan
  np.testing.assert_array_equal(none,signals(w,r,p))
  assert not none[:,:,2:5].any()
  r[:,1:10]=np.nan
  assert not signals(w,r,p).any()
 def test_blind(self):
  d=self.u.days;r=self.u.R
  x=check(d[110:150],d,r)
  for n in [110,136]:
   q=r.copy();q[n:]=4.
   y=query(d[110:n+1],d,q)
   np.testing.assert_array_equal(x[0][:n-109],y[0])
   np.testing.assert_array_equal(x[2],y[2])
 def test_whole(self):
  import score649 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(55,145,'2015Q1'),(145,238,'2016')]:
    days=d[start:stop]
    X,*_=check(days,d,self.u.R)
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
