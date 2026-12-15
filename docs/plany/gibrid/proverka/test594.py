from math import exp
from test592 import Check
import unittest
from scipy.integrate import quad
import core592 as old
from core594 import *
class Gamma(unittest.TestCase):
 def test_regularize(self):
  self.assertEqual(shape(0,0)[0],1)
  self.assertGreater(shape(22,0)[0],shape(1,0)[0])
  self.assertLess(shape(5,5)[0],1)
  for m in (1,5,20):
   self.assertAlmostEqual(shape(m,pi*pi/6)[0],1)
 def test_gamma_quadrature(self):
  for a,s,y,p in [(-8.,.1,.0004,5.),(0.,.3,.01,.5),(.1,.04,.5,9.)]:
   def integ(n):
    def f(t):
     x=a+t*s**.5
     return t**n*exp(-p*(x+y*exp(-x))-.5*t*t)
    return quad(f,-14,14,epsabs=1e-14,epsrel=1e-13)[0]
   mu=integ(1)/integ(0);C=(integ(2)/integ(0)-mu*mu)*s
   b,d=moments(*[np.array([x]) for x in [a,s,y,p,1.]])
   print('Gamma direct errors',abs(b[0]-a-mu*s**.5),abs(C-d[0]))
   self.assertLess(max(abs(b[0]-a-mu*s**.5),abs(C-d[0])),1e-8)
 def test_gn(self):
  a=np.zeros(4);v=np.array([.5,.5,.5,0]);y=np.array([0.,0.,1.,1.])
  alpha=np.array([2.,0,0,3])
  b,d=moments(a,v,y,alpha,np.full_like(a,.5))
  np.testing.assert_array_equal(b,[-1.,0.,.125,0])
  np.testing.assert_array_equal(d,[.5,.5,.25,0])
 def test_exp(self):
  a=np.array([.3,-1.,-.1,0.]);s=np.array([.2,.9,.03,0.]);y=np.array([0.,1.,np.nan,.5])
  np.testing.assert_allclose(moments(a,s,y,np.ones(4),a),old.moments(a,s,y),rtol=1e-14)
class Pairs(unittest.TestCase):
 def test_trace(self):
  for k in K:
   for end in (np.array([44,45]),np.array([45,46,49,89,101,108,110])):
    d=abs(end[:,None]-end)
    C=[np.maximum(k-d,0),2*PHI**d-PHI**np.abs(d-k)-PHI**(d+k),2*np.eye(len(d))-(d==k)]
    P=np.eye(len(d))-1/len(d)
    row=[np.trace(P@M@P)/len(d) for M in C]
    np.testing.assert_allclose(trace(k,end),row,atol=3e-14)
 def test_chain(self):
  m=np.r_[0:4,6:14,18:26,40:47]
  t=np.datetime64('2015-03-01T10:00')+m*np.timedelta64(10,'m')
  p=np.exp(m/100.)
  both,ix=proxies(t,p)
  np.testing.assert_array_equal(ix,[[4,8]])
  np.testing.assert_allclose(both,np.log(.0001))
  p[5]=p[4];p[11]=p[10]
  self.assertTrue(np.isnan(proxies(t,p)[0]).all())
  self.assertTrue(np.isnan(proxies(t[:4],p[:4])[0]).all())
 def test_double(self):
  t=np.datetime64('2015-03-01T10:00')+np.arange(19)*np.timedelta64(10,'m')
  p=[0,1,1,3,2,4,0,1,0,1,0,2,1,3,2,3,1,10,12]
  z=np.exp(np.array(p)/10)
  np.testing.assert_allclose(proxies(t,z)[0][0],np.log([.01,.04]))
  np.testing.assert_array_equal(proxies(t,z)[0],proxies(t[:16],z[:16])[0])
 def test_channels(self):
  x=np.arange(128);a=np.sin(x);b=np.cos(x/3)
  y=np.exp(a);y[30]=np.nan
  z=np.c_[a,b];z[51]=np.nan
  left=mom(y,z);right=mom(y,z[:,::-1])
  for k,i,j in zip(K,left,right):
   self.assertEqual(i['n'],max(30-k,0)+max(20-k,0)+max(76-k,0))
   self.assertEqual(i['cov'],j['cov'])
   self.assertAlmostEqual(i['cov'],i['du']-i['dw'])
  same=mom(y,np.c_[a,a]);opp=mom(y,np.c_[a,-a])
  for i,j in zip(same,opp):
   self.assertEqual(i['dw'],0)
   self.assertAlmostEqual(i['cov'],i['d'])
   self.assertLess(j['cov'],0)
   self.assertAlmostEqual(j['cov'],-i['cov'])
 def test_prefix(self):
  d=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]');z=np.arange(len(d))
  y=np.exp(np.sin(z*.3)-8)
  a=[(d,y),(d[::2],y[::2]),(d[::9],y[::9])]
  m=np.c_[np.sin(z*1.3),np.cos(z*2.7)]
  p=[m,m[::2],m[::9]];c=d[101];dates=d[101:105]
  cal=calibrate(a,p,c);F=replay(a,c,dates,cal)[0]
  xp=old.simulate(a,c,dates)[0]
  for h in H:np.testing.assert_allclose(F[h][:,:,1],xp[h][:,:,-1],rtol=2e-14)
  for j,key in enumerate(dates):
   cut=[(s[s<key],yy[s<key]) for s,yy in a]
   px=[m[s<c] for (s,_),m in zip(a,p)]
   rep=[(s,np.where(s>=key,9999,yy)) for s,yy in a]
   for A,P in [(cut,px),(rep,[np.where((s>=c)[:,None],999,m) for (s,_),m in zip(a,p)])]:
    other=calibrate(A,P,c);F2=replay(A,c,dates[[j]],other)[0]
    for h in H:np.testing.assert_array_equal(F2[h][0],F[h][j])
  empty=calibrate(a,[np.full_like(x,np.nan) for x in p],c)
  for val in empty[2:4]:
   for k in range(7,11):np.testing.assert_array_equal(val[:,k],val[:,0])
if __name__=='__main__':unittest.main()
