import numpy as np
from math import sqrt
rules='B XP T P OR Z H C V D M U VF DF MF UF'.split()
def pull(d,h,s):
 idx=d.searchsorted(s)-1;ok=idx>=0
 rows=np.zeros((len(s),4),'<i8')
 rows[ok]=h[idx[ok]];rows[rows[:,0]==0]=0
 z=rows[:,2:]*1.e-9;z[:,1]/=2;z/=1+z[:,0,None].copy()
 return rows,z,idx
def center(z,ok,m):
 return np.where(ok[:,None],z-m,0.)
def masks(d,i,v):
 assert i.min()>=22 and (v>d[i]).all()
 t=np.column_stack([d[i[:,None]-np.arange(23)],v])
 u,j=np.unique(t,return_inverse=True)
 ids=j.ravel()
 def total(vals):
  a=vals.sum()
  return np.r_[a,a-np.bincount(ids,weights=np.repeat(vals,24),minlength=len(u))]
 return total,t
def dot(x,y):
 return np.sum(x*y,axis=-1)
def nearest(A,K):
 def area(a,b,c):
  return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
 pts=sorted(set(map(tuple,A)))
 if len(pts)==1:return A[0]
 def chain(it):
  z=[]
  for a in it:
   while len(z)>1 and area(z[-2],z[-1],a)<=0:z.pop()
   z.append(a)
  return z[:-1]
 g=chain(pts)+chain(reversed(pts))
 if len(g)>=3 and all(area(a,b,(0,0))>=0 for a,b in zip(g,g[1:]+g[:1])):return np.zeros(2)
 a=np.array(g);d=np.roll(a,-1,0)-a
 p=np.einsum('ij,nj->ni',K,d)
 b=a+d*np.clip(-dot(a,p)/dot(d,p),0,1)[:,None]
 return b[np.argmin(dot(b,np.einsum('ij,nj->ni',K,b)))]
def optimum(A,K,a=None):
 if a is None:
  ki=np.linalg.inv(K)
  p=nearest(A,ki);t=np.einsum('ij,j->i',ki,p)
  t*=min(.5,sqrt(5.5/max(1.,dot(t,p))))
 else:
  u=dot(A,a);k=dot(a,np.sum(K*a,axis=1));delta=max(0.,u.min())+min(0.,u.max())
  t=a*np.clip(delta/(2*k),-sqrt(5.5/k),sqrt(5.5/k))
 if dot(t,t)<=1e-28:t[:]=0
 budget=dot(t,np.sum(K*t,axis=1));assert budget<=5.5+1e-12
 Q=dot(A,t).min()-budget;assert Q>=-1.e-10
 return t,Q,budget
def solve(z,rho,d,ix,v,lambdas):
 m=z.mean(0);x=z-m
 total,_=masks(d,ix,v)
 A=np.stack([total(u*(1-rho)) for u in x.T],axis=1)
 K=np.einsum('ni,nj->ij',x,x)+np.diag([44.,176.])
 result={}
 for name in rules[5:]:
  k=name[0];full=name.endswith('F')
  a=None if k=='U' else (np.array([0.,1.]) if k=='C' else np.array([1.,2.*float(lambdas[k])]))
  t,q,budget=optimum(A[:1] if full else A,K,a)
  b=dot(x,t);assert abs(b).max()<=.5+1e-12
  gain=total(np.log1p(b)-rho*b)
  g=gain[0] if full else min(gain)
  assert g>=q+dot(t,t*np.array([44,176]))-1e-10*max(1.,abs(g))
  result[name]=(1 if full else len(A),t,q,g,budget)
 for name,(_,_,q,_,_) in result.items():
  u=result['UF' if name.endswith('F') else 'U'][2]
  assert u+1e-10*max(1.,abs(u))>=q
 return m,result
