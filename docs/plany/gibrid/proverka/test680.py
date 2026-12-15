from core680 import *
from test654 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,unittest
import itertools
class Timing(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days
  x=self.u.rng.normal(size=(len(self.days),17,51))
  x[self.u.rng.uniform(size=x.shape)<.1]=np.nan
  self.raw=x
 def test_exact(self):
  r=np.tile(np.arange(51,dtype=float),(23,17,1))
  r[:,0]=2*r[:,0]+4
  t,z=estimate(*(s[:,0][None] for s in market(r)))
  assert t[0,-1]==1 and abs(t[0,[0,6,12,5]]).max()<1.e-12
  np.testing.assert_allclose(z[0,3:6],1.)
 def test_response(self):
  p=np.ones((4,51));v=p*np.array([[0.],[2.],[-1.],[1.]])
  v[-1,0]=1.e9
  a,b=responses(p,v,p>0,1.,1.,0.)
  np.testing.assert_allclose(a[:3,[0,6,12]],[[.5,0,0],[0,.5,0],[0,0,2/3]])
  assert a[3,6]<=1/51 and a[3,9]>.99999 and a[3,10]>1.e14
  assert abs(b[3,5]-1/51)<1.e-15
 def test_address(self):
  r=self.raw[:23].copy();r[:,1::2]=1;r[:,2::2]=-2
  m=market(r)
  assert not m[3][:,0].any()
  r[:,0]*=10
  np.testing.assert_equal(m[2][:,0],market(r)[2][:,0])
  r[:,1:]=1.
  t,z=estimate(*(s[:,0][None] for s in market(r)))
  assert not t.any() and z[0,0]==22 and not z[0,3:].any()
 def test_days(self):
  r=self.raw[:23].copy();r[2:11]=np.nan
  r[-1,0]=np.nan;r[-1,0,1]=1.
  t,z=estimate(*(s[:,0][None] for s in market(r)))
  assert z[0,0]==13 and z[0,2]==0 and not t.any()
  r[-1,0,3:7]=1.
  t,z=estimate(*(s[:,0][None] for s in market(r)))
  assert t[0,-1]
  r[:2]=np.nan
  t,z=estimate(*(s[:,0][None] for s in market(r)))
  assert z[0,0]==11 and not t.any()
 def test_direct(self):
  r=self.raw[:23].copy();r[9]=np.nan
  w,y,x,j=market(r)
  t,z=estimate(*(s[:,0][None] for s in (w,y,x,j)))
  def take(v):return v[:-1,0][w[:-1,0]],v[-1,0][w[-1,0]]
  x,d=take(x);y,v=take(y)
  d=(d-x.mean())/x.std();x=(x-x.mean())/x.std()
  v=(v-y.mean())/y.std();y=(y-y.mean())/y.std()
  p=np.mean(x*y)*d
  den=lambda u:1+p*p+u*u
  for i in range(3):
   def num(u):return [p*p-u*u,u*u-p*p,-2*p*u][i]
   a=np.maximum(num(v),0);b=a/den(v)
   l=np.roll(v,-1)
   want=[b.mean(),np.mean(np.maximum(num(l),0)/den(l)),np.mean(((-1 if i==1 else 1)*num(v))/den(v)),a.sum()/den(v).sum(),a.mean(),np.mean((v-p)**2/den(v))]
   np.testing.assert_allclose(want,t[0,6*i:6*i+6],atol=1.e-12)
   self.assertAlmostEqual(z[0,8+3*i],max(abs(np.delete(b,k).mean()-want[0]) for k in range(len(b))))
 def test_break(self):
  from core636 import grid,BAD
  d=np.asarray([BAD],dtype='datetime64[D]');q=d+np.timedelta64(600,'m')
  assert np.isnan(grid(d,d,q,np.ones(1),np.ones(1))).all()
 def test_future(self):
  dates=self.days[110:205]
  z=self.raw.copy();z[155:]=9
  a=check(dates,(self.days,self.raw))[0]
  b=query(dates,(self.days,z))[0]
  np.testing.assert_array_equal(a[:46],b[:46])
  assert not query(self.days[1:23],(self.days,self.raw))[0].any()
 def test_chain(self):
  import score680 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X=check(days,(d,self.raw))[0]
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
