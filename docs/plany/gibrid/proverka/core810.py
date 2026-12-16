import numpy as np
from math import fsum
eps=1.e-12
def drop(a,groups):
 _,idx=np.unique(groups,return_inverse=True)
 sums=np.bincount(idx,weights=a)
 k=int(sums.argmax())
 full=fsum(a)
 result=full-max(0.,sums[k])
 left=fsum(a[idx!=k]) if sums[k]>0 else full
 assert abs(result-left)<1e-14
 return left
class Ray:
 def __init__(self,f,g,y,w,s,v):
  self.s=s;self.v=v
  self.b=np.log1p((g-f)/f);self.w=w;self.q=y/f
  self.d=w*self.b*(self.q-1)
  self.d0=fsum(self.d)
  self.dv=drop(self.d,v)
  self.c=fsum(w*self.q*self.b**2*np.maximum(1,f/g))
 def derivative(self,t):
  return fsum(self.w*self.b*(self.q*np.exp(-t*self.b)-1))
 def value(self,t):
  x=self.b*t
  return self.w*(-self.q*np.expm1(-x)-x)
 def personal(self):
  return dict(d0=self.d0,dv=self.dv,c=self.c)
 def result(self):
  d1=self.derivative(1)
  gain=fsum(self.value(1))
  if self.d0<=0:best=0.
  elif d1>=0:best=gain
  else:
   lo,hi=0.,1.
   for _ in range(64):
    x=(lo+hi)/2
    if self.derivative(x)>0:lo=x
    else:hi=x
   best=fsum(self.value((hi+lo)/2))
  assert max(0.,gain)-1e-13<=best<=max(0.,self.d0)+1e-13
  return dict(**self.personal(),d1=d1,gain=gain,best=best,ds=drop(self.d,self.s))
def joint(rays,family):
 plain=family=='H'
 delta=min(z.d0 if plain else z.dv for z in rays)
 cap=max(z.c for z in rays)
 sign=1 if delta>eps else -1 if delta< -eps else 0
 lower=actual=0.
 if sign==1:
  assert cap>0.
  t=min(1.,delta/cap)
  lower=t*delta/2
  actual=min(fsum(z.value(t)) if plain else drop(z.value(t),z.v) for z in rays)
  assert actual+1e-14>=lower
 return dict(delta=delta,cmax=cap,sign=sign,lower=lower,actual=actual)
