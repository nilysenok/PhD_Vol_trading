from core727 import *
import unittest
from scipy.integrate import quad
def close(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1.e-10)
class Sequential(unittest.TestCase):
 def test_bump(self):
  for b in [.05,.5,1,3,50]:
   close(quad(lambda u:4*b*u*exp(-(b+1)*u),0,np.inf,epsabs=1.e-13,epsrel=1.e-13)[0],4*b/(1+b)**2)
   assert quad(lambda u:exp(-u),.5/b,2/b)[0]<=Q['X']+1.e-12
  close(quad(lambda u:exp(-u),a,4*a)[0],Q['X'])
  edges=logs(np.array([.5,2.,.499,2.01]))
  assert (edges[:2,1]>0).all() and (edges[2:,1]<0).all()
  with self.assertRaises(AssertionError):logs(np.array([0.]))
 def test_log(self):
  r,l=(sqrt(13)+1)/2,(sqrt(13)-1)/2
  f=lambda x:3/sqrt(13)*exp(-r*x if x>=0 else l*x)
  phi=lambda x:exp(-x*x/(2*e))/sqrt(2*np.pi*e)
  def area(fn,u,v):return quad(fn,u,v,points=[0] if u<0<v else None)[0]
  for d in [0,.5,-2,3,w*(l-r)/(l+r)]:
   assert area(phi,d-w,d+w)<=Q['L']+1.e-12 and area(f,d-w,d+w)<=Q['W']+1.e-12
   val=quad(lambda x:f(x)*np.cos(t*(x+d)),-np.inf,np.inf)[0]
   close(val,(np.exp(1j*t*d)*3/(3+t*t+1j*t)).real)
   assert val<=q+1.e-12
  close(area(f,-2*w*r/(l+r),2*w*l/(l+r)),Q['W'])
  close(area(phi,-w,w),Q['L'])
 def test_path(self):
  rng=np.random.default_rng(128)
  g=rng.normal(size=(12,17,3,6))/8;g[:5,:,2]=0
  for law,h,p,z in trajectory(g):
   j=laws.index(law)
   d=g[:,:,:,j].reshape(12,-1) if h==0 else g[:,:,H.index(h),j]
   alt=np.cumprod(np.exp(d[:,::-1]),axis=0)
   close(np.exp(p),alt.mean(1))
   end=np.array([np.prod(np.exp(np.delete(d,i,axis=0)),axis=0).mean() for i in range(len(d))])
   close(np.exp([z['low'],z['high']]),[min(end),max(end)])
 def test_cals(self):
  ds=np.arange('2014-10-01','2015-04-01',dtype='datetime64[D]')
  days=ds[-64:];ax=[]
  for i in range(17):
   d=np.delete(ds,-30) if i==0 else ds
   ax.append((d,np.linspace(.5,2,len(d))))
  F=np.ones((len(days),17,3))
  x,g,m=block(ax,days,F)
  assert not m[0].any() and m[-1].all() and not m[-30,0].any()
  for k in [1,30,31,32]:
   c=days[k-1]
   a=[(d[d<=c],y[d<=c]) for d,y in ax]
   v=block(a,days[:k],F[:k])
   for u,z in zip(v[1:],(g,m)):np.testing.assert_equal(u,z[:k])
   alt=block([(d,np.where(d>c,99.,y)) for d,y in ax],days,np.where((days>c)[:,None,None],100.,F))
   np.testing.assert_equal(alt[1][:k],g[:k])
  x1,z1,m1=block(ax,days[:32],F[:32]);x2,z2,m2=block(ax,days[32:],F[32:])
  assert not m2[0].any()
  for law,h,p,z in trajectory(np.concatenate([z1,z2])):close(p[31],p[32])
if __name__=='__main__':unittest.main()
