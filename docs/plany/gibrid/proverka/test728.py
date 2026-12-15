from core728 import *
from scipy.integrate import quad
from scipy.special import gammaln
import unittest
def close(x,y):np.testing.assert_allclose(x,y,rtol=1.e-9,atol=1.e-9)
class Fresh(unittest.TestCase):
 def test_gamma(self):
  close(polygamma(1,G),e)
  assert abs(polygamma(1,G)-e)<1.e-12
  for k in (G,1.):
   for r in [-9.,-1.,1.,6.]:
    for v in [.02,.5,2.]:
     def f(z):return np.exp(-z*z/2+k*(r+sqrt(v)*z-np.exp(r+sqrt(v)*z)))
     val=log(quad(f,-20,20,epsabs=1.e-110,epsrel=1.e-12)[0]*sqrt(v))
     for order in [32,56]:close(gamma(np.array([r]),np.array([v]),k,order),val)
 def test_moments(self):
  r=np.array([-5.,-1.,0.,.1,1.,4.]);v=np.array([.01,.4,.7,.01,.3,.2]);c=v/2
  x,t,_=action(r,v,c)
  close(x[:,0],(-.5*((r-c+e/2)**2-(r+e/2)**2))/(v+e))
  for fn in (laplace,lambda r,v:mixture(r,v,1)):
   z,y,q=fn(r,v)[:3]
   step=1.e-4
   def grad(i):return fn(r+step*i,v)
   for j,a in enumerate((y,q)):close((grad(-2)[j]-8*grad(-1)[j]+8*grad(1)[j]-grad(2)[j])/(12*step),a)
  assert (abs(x[:,1])<=alpha*abs(c)+1.e-11).all()
  for v in [.01,.2,1.]:
   r=np.array([-80.,-9.,-1.,1.,9.,80.])
   action(r,np.full_like(r,v),np.full_like(r,v*.9))
   for sign in (-1,1):
    for shift in (-.2,.3):
     def f(a):return np.exp(mixture(a-shift,v,sign)[0])/np.sqrt(2*np.pi*(tau+v))
     close(quad(f,-40,40)[0],1.)
   for shift in (0.,.8):
    def g(a):return np.exp(laplace(a-shift,v)[0])*alpha*beta/(alpha+beta)
    close(quad(g,-40,40,points=[shift])[0],1.)
 def test_empty(self):
  rng=np.random.default_rng(328)
  d=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
  y=rng.exponential(size=(17,len(d)))
  y[3,d==np.datetime64('2015-01-20')]=np.nan;y[1,45]=0.;y[2,25]=1.e-13
  ax=[(d,r) for r in y]
  q=np.full(17,.01);v=np.full(17,.2)
  for start in [12,22,23]:
   days=d[start:];init=np.full(17,0 if start<22 else 22)
   z=prior(ax,days,q,v,init)
   for h in H:
    out=one(z,h)[0]
    cold=~z[2]
    assert np.array_equal(out[cold],np.repeat(z[0][:,:,H.index(h)][cold,None],9,axis=1))
   for t in ((0,) if start<22 else (0,len(days)//2,-1)):
    c=days[t]
    for sub in [[(d[d<c],u[d<c]) for u in y],[(d,np.where(d>=c,1.e6,u)) for u in y]]:
     alt=prior(sub,days[[t]],q,v,init)
     for x1,x2 in zip(alt[:6],z[:6]):np.testing.assert_equal(x1,x2[[t]])
     for h in H:np.testing.assert_equal(one(alt,h)[0],one(z,h)[0][[t]])
 def test_zero(self):
  z=np.zeros((2,17));X=np.zeros((2,17,3))
  data=(X+1,None,z==0,z,z,X,(z,z,z,z,z,z))
  for h in H:close(one(data,h)[0],1.)
if __name__=='__main__':unittest.main()
