"""K606. Conditional joint moments and inclusion-exclusion on independent XP."""
from core602 import signals,flags,NAMES,H,gains
from math import fsum,sqrt
import numpy as np
from itertools import combinations
SUB=['P','U','D','PU','PD','UD','PUD']
RULES=['B','XP','C','A',*SUB,'PE','UE','DE']
def codes(x):
 return np.where(x[...,0]>=0,4*x[...,0]+2*x[...,1]+x[...,2],-1)
def labels(axes,days,pack,X,h):
 K=codes(X)
 out=[]
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(days)
  j=np.flatnonzero((idx+h<len(ds))&(K[:,i,0]>=0))
  j=j[(ds[idx[j]]==days[j])&np.isfinite(y[idx[j]+h])]
  v=ds[idx[j]+h];z=y[idx[j]+h]/pack[1][j,i,H.index(h)]
  assert np.isfinite(z).all() and (z>=0).all()
  out.append((days[j],v,z,K[j,i,0]))
 return out
def sums(z):
 e=z[z>1]-1.;f=1.-z[z<=1]
 return (len(z),len(e),fsum(e),fsum(f))
def level(p,u,d):
 return p*(1.+u)+(1.-p)*(1.-d)
def estimate(z,k):
 n,h,t,l=sums(z)
 p=(h+1)/(n+2);u=(t+.5)/(h+1);d=(l+.5)/(n+1-h)
 parent=level(p,u,d)
 m=sqrt(n)
 stats=np.array([sums(z[k==j]) for j in range(8)])
 cnt,exc,right,left=stats.T
 weights=(cnt+1.)/(n+8.)
 if n==0:
  pt,ut,dt=[np.full(8,v) for v in (p,u,d)]
 else:
  pt=(exc+m*p)/(cnt+m)
  ut=(right+m*p*u)/(exc+m*p)
  dt=(left+m*(1-p)*d)/(cnt-exc+m*(1-p))
 rho=np.column_stack([level(pt if 'P' in key else p,ut if 'U' in key else u,dt if 'D' in key else d) for key in SUB])
 if n>0:
  direct=(cnt+right-left+m*parent)/(cnt+m)
  np.testing.assert_allclose(direct,rho[:,-1],atol=1.e-14,rtol=1.e-12)
 dp=pt-p;du=ut-u;dd=dt-d
 expansion=parent+(u+d)*dp+p*du-(1-p)*dd+dp*(du+dd)
 np.testing.assert_allclose(expansion,rho[:,-1],atol=1.e-14*max(parent,1.),rtol=1.e-12)
 scale=(rho*weights[:,None]).sum(0)
 mult=rho/scale[None,:]
 np.testing.assert_allclose((mult*weights[:,None]).sum(0),1.,rtol=1.e-13)
 assert (mult>0).all() and np.isfinite(mult).all()
 shared=dict(n=n,hits=h,total=t,shortfall=l,p=p,u=u,d=d,level=parent,ready=(n>=22 and 0<h<n))
 cells=np.column_stack([stats,weights,pt,ut,dt,rho,mult])
 return shared,cells
def apply(xp,K,model):
 s,cells=model
 use=(K[:,0]>=0)&s['ready']
 assert np.array_equal(K[:,0]>=0,K[:,1]>=0)
 results=np.repeat(xp[:,None],12,axis=1)
 factors=np.column_stack([np.full(len(xp),s['level']),cells[K[:,0],14],cells[K[:,0],15:],cells[K[:,1],15:18]])
 results[use]*=factors[use]
 assert np.isfinite(results).all() and (results>0).all()
 return results,use
def mobius(loss):
 gain={'':0.,**{k:loss['XP']-loss[k] for k in SUB}}
 parts={}
 for key in SUB:
  parts[key]=fsum([(-1)**(len(key)-j)*gain[''.join(a)] for j in range(1,len(key)+1) for a in combinations(key,j)])
 sums=[fsum(v for key,v in parts.items() if len(key)==j) for j in (1,2,3)]
 excluded={k:loss['PUD'.replace(k,'')]-loss['PUD'] for k in 'PUD'}
 assert abs(fsum(sums)-gain['PUD'])<1.e-13
 for k in excluded:assert abs(excluded[k]-fsum(v for key,v in parts.items() if k in key))<1.e-13
 return parts,sums,excluded
