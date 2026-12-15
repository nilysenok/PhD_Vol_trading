from core672 import *
from itertools import product
from scipy.integrate import quad
from scipy.special import beta
import unittest
def model():
 return SimpleNamespace(l=5.,L=np.array([1.,10.]),rho=.4,r=np.array([.7,.1]),nu=np.array([.3,.3,.4]),gaps=np.zeros(2),P=np.array([[.3,.7],[.4,.6]]))
def panel():
 rng=np.random.default_rng(59)
 dates=pd.date_range('2014-01-01',periods=220)
 return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=np.exp(.2*rng.normal(size=len(dates))+np.sin(np.arange(len(dates))*2))*.001)) for t in NAMES],ignore_index=True)
class Checks(unittest.TestCase):
 def test_paths(self):
  p=model()
  for H in (2,6):
   p.rho=fsum(p.nu*RATES);p.gaps=fsum(p.nu*(RATES-p.rho)**2)*(1-p.P.diagonal())
   S,V,_=coefficients(p,p,H)
   for i in [0,1]:
    u=v=0.
    for path in product([0,1],repeat=H):
     a=i;w=1.;x=y=8.
     for b in path:
      w*=p.P[a,b];x=p.rho*x+(1-p.rho)*p.L[b];y=p.r[b]*y+(1-p.r[b])*p.l;a=b
     u+=w*x;v+=w*y
    self.assertAlmostEqual(u,5+3*p.rho**H+S[i,0]);self.assertAlmostEqual(v,5+3*V[i,0])
 def test_unknown(self):
  x=np.zeros((1,17),int);x[0,:8]=1;x[0,10]=-1
  J=breadth(x);self.assertEqual(J[0,0],-1);self.assertEqual(J[0,11],1)
  x[0,1]=0;self.assertEqual(breadth(x)[0,0],0)
 def test_ownaxis(self):
  a=SimpleNamespace(positions=[np.array([0,2,3,4,6])],d=np.arange(7),q=np.arange(7)[:,None],j=np.zeros((7,1),int),valid=np.ones((7,1),bool))
  a.valid[3,0]=False
  x,y,_,_=sample(a,7,0);np.testing.assert_equal(x,[0,4]);np.testing.assert_equal(y,[2,6])
  self.assertEqual(len(sample(a,6,0)[0]),1)
 def test_synthetic(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));days=d[130:165]
  raw=raw[~((raw.ticker==NAMES[0])&(raw.date==pd.Timestamp(d[129])))]
  obs=observations(raw,d[-1]);params=estimate_all(obs,days[0])
  self.assertTrue(all(p.count.min()>0 for p in params))
  X=issue(obs,days,params)
  self.assertTrue(np.all(X[22][0,0]==0))
  future=raw.copy();future.loc[future.date>=pd.Timestamp(days[-1]),'rv']*=200
  for fr in (future,raw[raw.date<pd.Timestamp(days[-1])]):
   a=observations(fr,d[-1]);q=estimate_all(a,days[0]);f=issue(a,days,q)
   for h in H:np.testing.assert_equal(f[h],X[h])
  axes=axis(raw)
  mem=[[pairs_for(axes,days,X[1],j,1,np.full((len(days),17),.001)) for j in range(3)]]
  fit=regress(mem,days[-1]+1)
  path=np.full((len(days),17,5),.001)
  F,_=forecasts(path,X[1],fit);self.assertEqual(F.shape,(len(days),17,23))
  params[0].count[0,0]=0
  self.assertFalse(issue(obs,days,params)[1].any())
 def test_profile(self):
  u=np.array([1.,2.,3.]);v=2*u;w=(1+u)**-2
  p=1-RATES
  fun=lambda r,z:fsum(w*(v-z-RATES[r]*u)**2)+22*(z-p[r])**2
  for i,t in enumerate(shift(u,v,w,p)):
   self.assertTrue(all(fun(i,t)<fun(i,t+d) for d in (-.001,.001)))
  self.assertTrue(np.all(shift(np.ones(100),np.zeros(100),np.ones(100)/4,p)==0))
 def test_scale(self):
  a=np.array([0,0,1,1]);b=np.array([0,1,0,1]);u=np.arange(1.,5.)
  self.assertFalse(rates(u*0+1,u,a,b).ok)
  p=rates(u,u[::-1],a,b);q=rates(u*32,u[::-1]*32,a,b)
  np.testing.assert_equal(p.mass,q.mass)
  np.testing.assert_equal(p.L*32,q.L)
  self.assertAlmostEqual(p.l,p.base*fsum(p.nu*p.offsets[0])+p.rho*p.l)
 def test_tied(self):
  p=weight(np.ones(3),np.ones(3))
  np.testing.assert_array_equal(p,np.ones(3)/3)
  a=np.array([.1,.2,.7])
  np.testing.assert_allclose(weight(np.full(3,.8),a),a,atol=1.e-15)
 def test_paths_a(self):
  p=model()
  for i in [0,1]:
   for h in (2,6):
    s=0
    for rest in product((0,1),repeat=h-1):
     x=(i,)+rest
     w=1.;run=1
     for a,b in zip(x,x[1:]):
      w*=p.P[a,b]
      if a!=b:w*=fsum(p.nu*RATES**run);run=0
      run+=1
     s+=w*fsum(p.nu*RATES**run)
    self.assertAlmostEqual(s,renewal(p.P,p.nu,h)[i])
 def test_hold(self):
  p=model();nu=p.nu
  for h in (2,6,23):
   np.testing.assert_allclose(renewal(np.eye(2),nu,h),fsum(nu*RATES**h))
   np.testing.assert_allclose(renewal(np.eye(2)[::-1],nu,h),fsum(nu*RATES)**h)
   np.testing.assert_allclose(renewal(p.P,np.array([0.,1.,0.]),h),RATES[1]**h)
 def test_donor(self):
  a=model();d=model()
  a.rho=fsum(a.nu*RATES)
  a.gaps=(1-a.P.diagonal())*fsum(a.nu*(RATES-a.rho)**2)
  d.nu=np.array([1.,0.,0.]);d.P=np.eye(2)
  S,V,A=coefficients(a,d,2)
  np.testing.assert_allclose(A[:,2],A[:,1])
  np.testing.assert_allclose(A[:,0],a.rho**2+a.P.diagonal()*fsum(a.nu*(RATES-a.rho)**2))
 def test_channels(self):
  a=model();d=model();a.L[:]=a.l
  z=contrasts(np.array([15]),np.array([2]),np.array([1]),a,d,5)[0]
  self.assertEqual(z[0],0);self.assertNotEqual(z[6],0)
  a=model();a.r[:]=a.rho
  z=contrasts(np.array([15]),np.array([2]),np.array([1]),a,d,5)[0]
  self.assertNotEqual(z[0],0);self.assertAlmostEqual(z[6],0)
if __name__=='__main__':unittest.main()
