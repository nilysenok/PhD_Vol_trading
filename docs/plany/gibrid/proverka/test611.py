from test610 import Ordered
from test608 import Strip,Options
from core611 import *
import unittest
class Relative(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
  self.pan={d:np.arange(1.,52.)*(1+int(d.astype(int))%3) for d in self.d}
 def test_profiles(self):
  E=np.cos(np.arange(22*17).reshape(22,17))
  for x in (E,E+3,np.ones_like(E)):
   m=project(x)
   np.testing.assert_allclose(m.mean(0),0.,atol=1.e-14)
   np.testing.assert_allclose(m[::-1],project(x[:,::-1]),atol=1.e-14)
  np.testing.assert_allclose(project(np.ones_like(E)),0.,atol=1.e-14)
 def test_trajectory(self):
  for h in H:
   mem=[];prior=[]
   for start,end in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
    c=np.datetime64(start);dt=self.d[(self.d>=c)&(self.d<np.datetime64(end))]
    pack=signals(self.ax,c,dt,self.pan)
    X,b,mem,t=sequence(self.ax,dt,pack,h,mem,start)
    coeff=train(prior,c,{},[])
    xp=pack[2][:,:,H.index(h)]
    f=forecast(X,xp,pack[3],coeff)
    if not prior:self.assertTrue((f[:,:,1,None]==f[:,:,2:]).all())
    else:self.assertTrue((f[:,:,1,None]!=f[:,:,2:]).any())
    prior.extend(t)
    for k,r in enumerate(RULES[2:],2):
     err=abs(np.log(f[:,:,k]/xp).sum(1)).max()
     if not r.endswith('G'):self.assertLess(err,1.e-10)
    if np.datetime64(start)>self.c:self.assertGreater(err,.00001)
 def test_truncate(self):
  dates=self.d[(self.d>=self.c)&(self.d<self.c+66)]
  pack=signals(self.ax,self.c,dates,self.pan)
  x=sequence(self.ax,dates,pack,1,[],1)[0]
  for j in (0,22,23,-1):
   s=dates[j];q=dates[dates<=s]
   for A,P in [([(d[d<s],y[d<s]) for d,y in self.ax],{d:a for d,a in self.pan.items() if d<s}),([(d,np.where(d>=s,999.,y)) for d,y in self.ax],{d:a*(999. if d>=s else 1.) for d,a in self.pan.items()})]:
    v=signals(A,self.c,q,P)
    np.testing.assert_array_equal(x[j],sequence(A,q,v,1,[],1)[0][-1])
  self.assertTrue(ready(pack)[-1])
  pack[5][-1,1,0]-=np.timedelta64(1,'D')
  self.assertFalse(ready(pack)[-1])
  pack[1][-2,1]-=1
  self.assertFalse(ready(pack)[-2])
 def test_control(self):
  E=np.cos(np.arange(22*17).reshape(22,17))
  x=build(E,-np.ones((17,16)))
  donor=np.roll(x,-1,axis=0)
  for k in 'BAV':
   g0=regressors(x,k+'G',donor);r=regressors(x,k+'R',donor)
   np.testing.assert_array_equal(g0[:,:3],r)
   np.testing.assert_array_equal(regressors(x,k+'C',donor)[:,-1],np.roll(r[:,-1],-1))
   np.testing.assert_allclose(r.sum(0),0.,atol=1.e-13)
   self.assertEqual(g0[0,-1],1 if k=='A' else -1)
if __name__=='__main__':unittest.main()
