from core655 import *
from test654 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,unittest
class Nodes(unittest.TestCase):
 def setUp(self):
  self.u=Tetrad();self.u.setUp()
  self.days=self.u.days
  self.j=[(d,x,x*self.u.rng.uniform(0.,1.,len(d))*(self.u.rng.uniform(size=len(d))>.5)) for d,x in self.u.ax]
 def test_limits(self):
  base=np.array([.123,.43,1.3])
  np.testing.assert_array_equal(update(base,np.zeros(4)),base)
  assert update(base,np.array([4.,0.,0.,0.]))[1]==base[1]
  assert update(P0,np.array([11.,11.,22.,0.]))[0]>P0[0]
 def test_grid(self):
  d=self.days[:80];j=self.j
  z=np.ones((len(d),17),int)
  row=records(d,j,z,1,np.ones_like(z))
  fit=combine([row],self.days[80])
  np.testing.assert_allclose(fit[4][:,-1,0],79)
  for node in fit[2].values():np.testing.assert_array_equal(node[:,1],node[:,-1])
  assert not fit[0]['history']
  arg=np.flatnonzero(row[2]==0)
  row[5][arg,2]+=row[5][arg,1]
  now=combine([row],self.days[80])
  np.testing.assert_array_equal(now[4][0],fit[4][0])
  assert not np.array_equal(now[4][1],fit[4][1])
  with self.assertRaises(AssertionError):combine([row],d[-1])
 def test_mass(self):
  dates=self.days
  i=np.arange(4);z=np.array([0,2,2,3])
  row=(dates[i],dates[[4,4,4,6]],i,z,z,np.ones((4,4)))
  fit=combine([row],dates[7])
  np.testing.assert_array_equal(fit[4][3,:,0],[1/3,0.,2/3,0.,1.])
  np.testing.assert_array_equal(fit[4][1,:,0],[.5,0.,.5,1.,2.])
 def test_time(self):
  d=self.days[130:230];xp=np.ones((len(d),17))
  now=check(d,self.j,xp)[1]
  change=[(ds,np.where(ds>=d[40],1.,y),np.where(ds>=d[40],0.,j)) for ds,y,j in self.j]
  np.testing.assert_array_equal(now[:41],states(d,change,xp)[1][:41])
  assert not np.array_equal(now,states(d,change,xp)[1])
  self.j[1]=tuple(np.delete(v,135) for v in self.j[1])
  assert (states(d,self.j,xp)[1][6]==-1).all()
 def test_zero(self):
  d=self.days[130:230];xp=np.ones((len(d),17))
  self.j[1][1][135]=0.;self.j[1][2][135]=0.
  self.j[2][1][133]=1.;self.j[2][2][133]=0.
  z=check(d,self.j,xp)[1]
  assert (z[6]==-1).all() and z[4,2]==0
  row=records(d,self.j,z,1,xp)
  a=row[5][(row[2]==1)&(row[1]==d[5])]
  np.testing.assert_array_equal(a,[[1.,0.,0.,0.]])
 def test_chain(self):
  import score655 as s
  s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
  d=self.days
  for h in H:
   mem=[]
   for start,stop,blk in [(110,200,'2015Q1'),(200,300,'2016')]:
    days=d[start:stop]
    fit=combine(mem,days[0])
    path=np.ones((len(days),17,5))
    z=check(days,self.j,path[:,:,1])[1]
    X,F,cl=issue(path,z,fit)
    if mem:
     assert fit[0]['history']
     for label in 'SVA':
      for mode in 'LEGUC':
       assert np.max(abs(F[:,:,RULES.index(label+'R')]-F[:,:,RULES.index(label+mode)]))>1.e-10
    else:
     assert (F==1.).all()
     mem.append(records(days,self.j,z,h,path[:,:,1]))
     assert all(x['active'] for x in assess(combine(mem,d[200]),[1]*17))
    key=dict(branch='synthetic',block=blk)
    frame=s.pd.DataFrame([dict(date=dt,ticker=NAMES[i],rv=v) for i,(ds,y) in enumerate(self.u.ax) for dt,v in zip(ds,y) if dt in days])
    y=s.split(key,days,frame,self.u.ax,None,F,h)
    s.score(dict(**key,h=h),y,F,np.zeros_like(y),days)
  s.decisions()
  assert len(s.dec)==9
if __name__=='__main__':unittest.main()
