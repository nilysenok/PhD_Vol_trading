from core653 import *
from test652 import Timed,Flow,Tetrad,Ordered,Marginals,Online,unittest
class Cohorts(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days[120:180]
  self.a=[(ds[120:180],z[120:180].copy()) for ds,z in self.u.ax]
  self.xp=np.exp(self.u.rng.normal(size=(60,17,3)))
 def test_gap(self):
  d=self.days
  self.a[0]=tuple(np.delete(v,[6,7]) for v in self.a[0])
  full=check(d,self.a,self.xp)
  assert full[1][:10].tolist()==[-1,-1,0,1,2,3,4,4,4,5]
  assert full[2][1][7,0]==d[8]
  p=check(d[10:],self.a,self.xp[10:])
  assert (p[1][:2]==-1).all()
 def test_zero(self):
  for ds,y in self.a:y[3]=0.
  self.a[1][1][4]=0.;self.a[2][1][5]=-1.
  p=check(self.days,self.a,self.xp)
  assert p[1][4:7].tolist()==[1,3,3] and p[2][7][3,1]==0.
  one=np.ones_like(self.xp)
  q=check(self.days,self.a,one)
  assert q[2][6].all() and not q[2][8].any()
  for a in q[0].values():assert not a[:,:,0].any()
 def test_future(self):
  d=self.days
  x=self.xp.copy();x[16:]*=33.
  after=[(ds,np.where(ds>=d[15],99.,y)) for ds,y in self.a]
  base=check(d,self.a,self.xp)
  for axes,xp in [(after,x),(self.a,self.xp)]:
   p=query(d,axes,xp)
   for h in H:np.testing.assert_array_equal(p[0][h][:16],base[0][h][:16])
  unit=query(d,[(ds,8*y) for ds,y in self.a],8*self.xp)
  for h in H:np.testing.assert_array_equal(unit[0][h],base[0][h])
 def test_names(self):
  x=check(self.days,self.a,self.xp)
  for h in H:
   z=x[0][h][2:]
   q=x[2][7]
   for j in range(3):
    np.testing.assert_array_equal(z[:,:,19+2*j],z[:,:,6*j+1]*(q-1))
    np.testing.assert_array_equal(z[:,:,20+2*j],z[:,:,6*j+5]*(q-1))
   rot=np.roll(np.arange(17),-1)
   t=query(self.days,[self.a[k] for k in rot],self.xp[:,rot])[0][h]
   np.testing.assert_allclose(z[:,rot,:],t[2:],atol=2.e-13,rtol=0.)
 def test_ratio(self):
  out=check(self.days,self.a,self.xp)
  ix,v,M,A,k,eta,de,q,b,F,G,cur,old=out[2]
  assert not de.any()
  np.testing.assert_allclose(((F/F.mean(1)[:,None]-1)*(q-1)).mean(1),k,atol=1.e-13)
  np.testing.assert_allclose((F/(1+b)).sum(1),F.sum(1),atol=1.e-12)
  assert abs(b.mean(1)).max()<1.e-12
 def test_chain(self):
  import score653 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X=check(days,self.u.ax,np.exp(self.u.rng.normal(size=(len(days),17,3))))[0][h]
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
