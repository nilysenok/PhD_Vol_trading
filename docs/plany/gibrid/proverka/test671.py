from core671 import *
from itertools import product
from scipy.integrate import quad
from scipy.special import beta
import unittest
def model():
 return SimpleNamespace(l=5.,L=np.array([1.,10.]),rho=.4,r=np.array([.7,.1]),kappa=8.,P=np.array([[.3,.7],[.4,.6]]))
def panel():
 rng=np.random.default_rng(59)
 dates=pd.date_range('2014-01-01',periods=220)
 return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=np.exp(.2*rng.normal(size=len(dates))+np.sin(np.arange(len(dates))*2))*.001)) for t in NAMES],ignore_index=True)
class Checks(unittest.TestCase):
 def test_paths(self):
  p=model()
  for H in (2,6):
   S,V,_=coefficients(p,p,H)
   for i in [0,1]:
    u=v=0.
    for path in product([0,1],repeat=H):
     a=i;w=1.;x=y=8.
     for b in path:
      w*=p.P[a,b];x=p.rho*x+(1-p.rho)*p.L[b];y=p.r[b]*y+(1-p.r[b])*p.l;a=b
     u+=w*x;v+=w*y
    self.assertAlmostEqual(u,5+3*p.rho**H+S[i,0]);self.assertAlmostEqual(v,5+3*V[i,0])
 def test_beta(self):
  for h in [2,6,23]:
   a=3.;b=4.
   m=quad(lambda u:u**(a+h-1)*(1-u)**(b-1),0,1)[0]/beta(a,b)
   self.assertAlmostEqual(power(a/(a+b),a+b,h),m)
   self.assertGreater(m,power(a/(a+b),a+b,h//2)*power(a/(a+b),a+b,h-h//2))
 def test_boundary(self):
  p=model()
  for k in (0.,1.,.5):
   p.rho=k;p.L[:]=p.l;p.r[:]=k
   x=contrasts(np.array([1]),np.array([3]),np.array([1]),p,p,22)
   self.assertLess(np.max(abs(x[0,[0,4,5,6,10,11]])),1e-14)
   if k in (0,1):self.assertEqual(x[0,12],0.)
 def test_channels(self):
  p=model();d=model()
  calc=lambda:contrasts(np.array([20]),np.array([4]),np.array([0]),p,d,5)[0]
  p.L[:]=p.l
  z=calc();self.assertEqual(z[0],0);self.assertNotEqual(z[6],0)
  p=model();p.r[:]=p.rho;z=calc()
  self.assertAlmostEqual(z[6],0);self.assertNotEqual(z[0],0)
  d.L*=4;d.l*=4;d.r[:]=1;d.kappa*=2
  y=calc();self.assertEqual(y[5],z[5]);self.assertNotEqual(y[11],z[11]);self.assertNotEqual(y[17],z[17])
  self.assertAlmostEqual(y[11],np.log(20/(5+15*.4**6)))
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
if __name__=='__main__':unittest.main()
