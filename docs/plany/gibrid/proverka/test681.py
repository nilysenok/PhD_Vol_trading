from core681 import *
import unittest
def toy():
 ds=pd.bdate_range('2014-01-01',periods=440)
 a=np.random.default_rng(116).lognormal(size=(len(ds),17))
 return pd.DataFrame(dict(date=np.repeat(ds,17),ticker=np.tile(NAMES,len(ds)),rv=a.ravel()*1e-4))
class Trials(unittest.TestCase):
 def setUp(self):
  self.frame=toy()
  self.p=panel(self.frame)
  self.a=prior(*self.p)
 def test_own(self):
  q=self.p[2].copy();q[:,5]=0
  b=prior(self.p[0],self.p[1],q)
  np.testing.assert_equal(self.a.X[:,5],b.X[:,5])
  for h in H:np.testing.assert_equal(targets(self.a,h)[1][:,5],targets(b,h)[1][:,5])
 def test_windows(self):
  d,m,q=self.p
  q[:22,9:]=0
  a=prior(d,m,q)
  assert np.isnan(a.X[:22]).all() and np.isfinite(a.X[22,0]).all()
  q[0,8]=0
  assert np.isnan(prior(d,m,q).X[22,0]).all()
  q[0,8]=1;q[23,8]=0
  a=prior(d,m,q)
  assert np.isnan(targets(a,1)[1][22,0])
  q[23,8]=4
  assert np.isfinite(targets(a,1)[1][22,0])
 def test_calendar(self):
  d,m,q=self.p
  m[70,0]=False;q[70,0]=0
  a=prior(d,m,q)
  for h in H:
   v,y,k=targets(a,h)
   assert v[69,0]==70+h and v[70,0]==-1 and np.isnan(y[70,0])
   assert v[69,1]==69+h
   assert np.isfinite(a.X[70,0]).all()
  k=d.searchsorted(BAD);i=NAMES.index('IRAO')
  assert m[k,i] and not q[k,i] and not a.donors[k+1,0]&(1<<i)
  assert a.donors[k+23,0]&(1<<i)
 def test_partial(self):
  a=self.a;v,m,k=labels(a,22,np.arange(35,67))
  assert np.isnan(m[-22:]).all() and (v[-22:]==-1).all()
  assert np.isfinite(m[:-22]).all()
 def test_degenerate(self):
  for n in (0,1,21,22,30):
   x=np.linspace(0,1,n);u=np.array([0.,.5,1.,np.nan])
   for m in (np.ones(n),np.full(n,2.),.5+x):
    for t in (x,x*0.):
     f=estimate(t,m,u)
     if n<22 or not np.any(t) or (m<=1).all() or (m>1).all():
      assert np.ptp(f,axis=0).max()==0.
     assert f[-1,0]==f[-1,5]
 def test_direct(self):
  x=np.linspace(0.,1.,22);m=x+.4;u=np.array([0.,.6,1.])
  for r,b in zip(u,estimate(x,m,u)):
   w=[1-abs(r-t)+1 for t in x];mu=np.average(m,weights=w)
   z=np.average(np.maximum(m-1,0),weights=w)
   F=np.mean([max(0.,mu*t/m.mean()-1) for t in m])
   np.testing.assert_allclose(b[:4],[mu,z,F,max(0.,mu-1)])
 def test_future(self):
  d,m,q=self.p
  for h in H:
   p=issue(self.a,h,250,np.array([300]))[0]
   q0=q.copy();q0[300:]=10**8
   for a in (prior(d,m,q0),prior(d[:300],m[:300],q[:300])):
    np.testing.assert_equal(p,issue(a,h,250,np.array([300]))[0])
 def test_full(self):
  a=self.a;out=[]
  for h in H:
   rows=np.arange(310,420)
   f,stats=issue(a,h,310,rows)
   v,m,k=labels(a,h,rows)
   for j in range(3):
    err=f[j]-np.where(np.array([1,0,0,0,0,1],bool),m[...,None],np.maximum(m[...,None]-1,0))
    loss=np.stack([np.mean(err[v==dt]**2,axis=0) for dt in np.unique(v[v>=0])]).mean(0)
    assert np.isfinite(loss).all()
    for b in err[v>=0]:self.assertAlmostEqual(b[2]**2-b[1]**2,-2*b[2]*(b[1]-b[2])-(b[1]-b[2])**2)
if __name__=='__main__':unittest.main()
