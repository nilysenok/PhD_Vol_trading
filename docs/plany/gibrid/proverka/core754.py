from core753 import *
from fractions import Fraction
from math import fsum
rules='AEWUH'
def stamp(t):
 x=civil(t)
 assert (x.sum(-1)<=1).all()
 return x
def empirical754(t,s,h,backup):
 if len(t)<=h:return backup
 starts=t[:-h];offset=t[h:]-starts;n=len(starts)
 grid=s[:,None]+offset
 lo,hi=grid.min(),grid.max()
 x=stamp(np.arange(lo,hi+1))[grid-lo]
 sel=weekday(s[:,None])==weekday(starts)
 a=x.sum(1).astype(int);b=(x*sel[:,:,None]).sum(1).astype(int)
 numer=a+b*n;den=n*(1+sel.sum(1))
 return np.array([[float(Fraction(int(t),int(total))) for t in row] for row,total in zip(numer,den)])
def project(p,code,fixed,horizons):
 end=len(p);r=max(horizons);den=[1]*(end+1)
 for t in range(end-1,-1,-1):den[t]=p[t].denominator*den[t+1]
 slots={h:[0]*3 for h in horizons}
 counts=[1]+[0]*(r-1)
 for t,q in enumerate(p):
  a,b=q.numerator,q.denominator
  j=code[t]
  if j>=0:
   for h in horizons:slots[h][j]+=counts[h-1]*a*den[t+1]
  counts=[counts[0]*(b-a)]+[v*(b-a)+u*a for u,v in zip(counts,counts[1:])]
 for h,v in slots.items():
  if fixed[h]>=0:v[fixed[h]]+=sum(counts[:h])
  assert 0<=sum(v)<=den[0]
  slots[h]=[float(Fraction(a,den[0])) for a in v]
 return slots
def build(s,cal,cut,horizons=H):
 train=[x[x<cut] for x in cal]
 u=np.unique(np.concatenate(train));N=len(u);ni=len(train)
 if not N:raise ValueError('empty training history')
 grid=np.arange(u.min(),cut)
 full=np.arange(s.min(),s.max()+111)
 offset=full[0]
 mapped=stamp(full)
 types=(mapped.astype(int)*np.arange(1,4)).sum(1)-1
 future=s[:,None]+np.arange(1,111)
 idx=np.sort(np.where((weekday(future)<5)&~fest(future),future,10**8),axis=1)[:,np.array(horizons)-1]-offset
 assert idx.max()<=len(full)-1
 a={h:mapped[idx[:,j]].astype(float) for j,h in enumerate(horizons)}
 out={h:np.empty((len(s),ni,3,5)) for h in horizons}
 tot=sum(map(len,train))
 cache={};ecache={}
 for i,t in enumerate(train):
  if t.tobytes() not in ecache:ecache[t.tobytes()]={h:empirical754(t,s,h,a[h]) for h in horizons}
  alpha=Fraction(len(t)*ni*N+22*tot,ni*N*(N+22))
  for j,h in enumerate(horizons):
   out[h][:,i,:,0]=a[h]
   out[h][:,i,:,1]=ecache[t.tobytes()][h]
  for k,key in enumerate([(0,alpha),(1,Fraction(1)),(1,alpha)],2):
   if key not in cache:
    special,rate=key
    kind=lambda x:weekday(x)+7*special*fest(x)
    n=np.bincount(kind(grid),minlength=14).tolist()
    d=np.bincount(kind(u),minlength=14).tolist()
    prob=[rate*Fraction(2*b+1,2*c+2) for b,c in zip(d,n)]
    probs=[prob[z] for z in kind(full)]
    z=types.tolist()
    rows=[project(probs[j+1:j+67],z[j+1:j+67],dict(zip(horizons,types[t].tolist())),horizons) for j,t in zip((s-offset).tolist(),idx)]
    cache[key]={h:np.array([r[h] for r in rows]) for h in horizons}
   for h in horizons:out[h][:,i,:,k]=cache[key][h]
 for q in out.values():assert np.isfinite(q).all() and q.min()>=0 and q.sum(2).max()<=1+1.e-14
 return out
