from core654 import *
from test650 import Flow,Tetrad,Ordered,Marginals,Online,unittest
class Interpolate(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days
  self.j=[(d,x,x*self.u.rng.uniform(0.,1.,len(d))) for d,x in self.u.ax]
 def test_linear(self):
  Z=np.tile(np.r_[np.arange(22),8.25,8.5][:,None],(1,17))
  D=np.stack([Z+1,2*Z-7,1.5-Z],axis=-1)
  F,ok,l,u,w,lo,hi=bracket(Z,D,np.arange(22),23)
  assert ok.all() and (l==8).all() and (u==9).all() and (w==.5).all()
  assert not F[:,::6][:,:3].any()
  assert (F[:,1]==-1.).all()
  assert (F[:,7]==-2.).all()
  assert (F[:,13]==1.).all()
 def test_near(self):
  z=np.r_[np.tile([-1.,1.],10),-1.e-13,1.e-13,3.,0.]
  Z=np.tile(z[:,None],(1,17));D=np.ones((24,17,3))
  F,ok,l,u,*_=bracket(Z,D,np.arange(22),23)
  assert ok.all() and (l==18).all() and (u==19).all()
  assert not bracket(Z,D,np.arange(22),22)[0].any()
  assert not bracket(Z*0,D,np.arange(22),22)[0].any()
 def test_exclusion(self):
  dates=self.days[21:60];a=check(dates,self.j)
  assert a[2][4]==22 and a[2][3]==21
  assert (a[4][4][a[0][4,:,18]>0]<self.days[23]).all()
  self.j[1]=tuple(np.delete(v,35) for v in self.j[1])
  z=check(dates,self.j)
  assert not z[3][15:17].any() and z[3][17] and (z[2][15:17]==22).all()
  assert not z[0][15:17].any()
 def test_bad(self):
  idx=self.days.searchsorted(BAD)
  x=check(self.days[idx+1:idx+4],self.j)
  assert x[3].tolist()==[False,False,True]
 def test_future(self):
  t=self.days[130:200]
  x=check(t,self.j)[0]
  new=[(d,np.where(d>=t[15],99.,y),np.where(d>=t[15],0.,j)) for d,y,j in self.j]
  np.testing.assert_array_equal(x[:16],query(t,new)[0][:16])
  unit=query(t,[(d,y*16,j*16) for d,y,j in self.j])[0]
  np.testing.assert_allclose(x,unit,atol=1.e-12,rtol=0.)
 def test_paths(self):
  def path(x):
   rv=sum(x*x)
   return rv,max(0.,rv-np.pi/2*sum(abs(x[1:]*x[:-1])))
  r,s=map(path,[np.array([1.,0.,1.]),np.array([1.,1.,0.])])
  assert r[0]==s[0] and r[1]>s[1]
 def test_chain(self):
  import score654 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.u.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    X=check(days,self.j)[0]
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
