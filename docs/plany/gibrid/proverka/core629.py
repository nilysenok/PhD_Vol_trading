"""K632. Exact finite convex hull and weighted time blocks."""
from core627 import *
from itertools import combinations
RULES='B XP T P OR'.split()+[s+l for s in 'VJD' for l in 'RCMQ']
def hull(P):
 n=len(P)
 opts=[]
 for i,p in enumerate(P):
  w=[Q(0)]*n;w[i]=Q(1)
  opts.append((dot(p,p),w))
 for i,j in combinations(range(n),2):
  p=P[i];v=tuple(t-u for t,u in zip(P[j],p))
  vv=dot(v,v)
  if vv:
   t=-Q(dot(v,p))/vv
   if 0<t<1:
    w=[Q(0)]*n;w[i]=1-t;w[j]=t
    a=combine(P,w)
    opts.append((dot(a,a),w))
 d2,w=min(opts,key=lambda z:z[0]);a=combine(P,w)
 if all(dot(z,a)>=d2 for z in P):
  return certificate(P,w),w
 for i,j,k in combinations(range(n),3):
  v=[area(P[j],P[k]),area(P[k],P[i]),area(P[i],P[j])]
  den=sum(v)
  if den and all(t*den>0 for t in v):
   w=[Q(0)]*n
   w[i],w[j],w[k]=[Q(t)/den for t in v]
   a=certificate(P,w)
   assert a==(0,0)
   return a,w
 raise AssertionError('missing hull witness')
def groups(days,kind):
 n=len(days)
 assert n>=2 and np.all(days[:-1]<days[1:])
 idx=np.arange(n)
 if kind=='M':return idx*0
 if kind=='C':return 1-idx%2
 if kind=='R':return (idx>=n//2).astype(int)
 assert kind=='Q'
 return np.unique(days.astype('datetime64[M]').astype(int)//3,return_inverse=True)[1]
def labels(axes,days,h,X,path):
 s,v,x,r=examples(axes,days,h,X,path[:,:,1])
 ok=x[:,0]==1
 assert np.all(s.astype('datetime64[M]').astype(int)//3==v.astype('datetime64[M]').astype(int)//3)
 return s[ok],v[ok],x[ok],r[ok]
def scenario(X,r,days,idx,n,kind):
 N=len(days)
 gi=groups(days,kind)
 size=np.bincount(gi)
 w=N/size[gi[idx]]/n[idx]
 slices=[np.flatnonzero(gi[idx]==i) for i in range(len(size))]
 P=[]
 for count,rows in zip(size,slices):
  raw=exact(X[rows],r[rows,None],n[idx[rows]])[0]
  P.append(tuple(q*Q(N,int(count)) for q in raw))
 a,mix=hull(P)
 d=math.hypot(*map(float,a))
 if d:
  u=-np.array(a,float)/d
  z=X[:,0]*u[0]+X[:,1]*u[1]
  assert abs(z).max()<=1.+1.e-14
  A=max(fsum((w*z*z)[i]) for i in slices)
  t=min(.5,d/(22+4*A));b=t*u
 else:
  assert a==(0,0);A=t=0.;b=np.zeros(2)
 q=X[:,0]*b[0]+X[:,1]*b[1]
 diff=w*(r*q-np.log1p(q))
 loss=[fsum(diff[i]) for i in slices]
 assert np.isfinite(loss).all()
 assert max(loss)<=-d*t+2*A*t*t+1.e-9
 assert max(loss)+11*t*t<=1.e-9
 return b,d,A,t,[dict(scenario=j,count=int(size[j]),g0=str(p[0]),g1=str(p[1]),weight=str(mix[j]),a0=str(a[0]),a1=str(a[1]),squared=str(dot(a,a)),delta=loss[j]) for j,p in enumerate(P)]
def solve(mem,c,key,params,certs):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');x=np.empty((0,7));r=np.empty(0)
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 assert (x[:,0]==1).all()
 days,idx,n=np.unique(s,return_counts=True,return_inverse=True)
 N=len(days);beta={}
 for i,label in enumerate('VJD'):
  X=x[:,1+2*i:3+2*i]
  for kind in 'RCMQ':
   name=label+kind
   if N>=22:b,d,A,t,rows=scenario(X,r,days,idx,n,kind)
   else:b=np.zeros(2);d=A=t=0.;rows=[]
   beta[name]=b
   params.append(dict(**key,rule=name,N=N,last=str(v.max()) if len(v) else '',norm=d,energy=A,step=t,t0=b[0],t1=b[1],scenarios=len(rows)))
   certs.extend(dict(**key,rule=name,**row) for row in rows)
 return beta
def predict(path,X,beta):
 series=[]
 for r in RULES[5:]:
  k='VJD'.index(r[0])*2+1
  t=beta[r]
  den=1.+(X[:,:,k]*t[0]+X[:,:,k+1]*t[1])
  assert den.min()>=.5-1.e-14 and den.max()<=1.5+1.e-14
  series.append(path[:,:,1]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=-1)
 assert F.shape[-1]==17 and np.isfinite(F).all() and (F>0).all()
 return F
