"""K668 renewal reward model. State given by yesterday's leave-one-out threshold."""
from core660 import *
from core664 import statuses
import pandas as pd
def states(raw,end):
 d,I=statuses(raw,end)
 x=I+2*((I.sum(1)[:,None]-I)>=8)
 x[(I<0).any(1),:]=-1
 return d,x
def est(x):
 mask=(x[:-1,0]>=0)&(x[1:,0]>=0)
 i=np.arange(17)
 N=np.zeros((17,4,4),int)
 np.add.at(N,(i[None,:],x[:-1][mask],x[1:][mask]),1)
 row=N.sum(0)+1
 pooled=row/row.sum(1)[:,None]
 S=N+22*pooled
 M=S/S.sum(2)[:,:,None]
 for a in M,pooled:
  assert (a>0).all() and abs(a.sum(-1)-1).max()<1.e-13
 return N,pooled,M,S
def paths(P,T=44):
 # Rows W correspond to x=0,2. Alive rows are 1,3.
 mass=np.array([0.,1.])
 killed=mass.copy();alive=mass.copy()
 p=np.zeros(T+1);free=p.copy();o=p.copy();o[0]=1
 A=P[::2,:]
 B=A.copy();B[0,2:]=0
 C=P[1::2,1::2].copy();C[0,1]=0
 for k in range(1,T+1):
  full=np.einsum('i,ij->j',mass,A)
  cut=np.einsum('i,ij->j',killed,B)
  mass=full[::2];killed=cut[::2]
  p[k]=cut[1::2].sum();free[k]=full[1::2].sum()
  if k<T:
   alive=np.einsum('i,ij->j',alive,C)
   o[k]=alive.sum()
 assert p.sum()<=1+1.e-12 and free.sum()<=1+1.e-12 and (free>=p-1.e-13).all()
 return p,free,o
def kernel(o):
 w=-np.diff(o)/np.arange(1,len(o))
 K=np.r_[np.cumsum(w[::-1])[::-1],0.]
 assert abs(K.sum()-1)<1.e-12 and K.min()>=-1.e-13
 return K
def geo(o):
 lo=0.;hi=1.;idx=np.arange(len(o)-1)
 for it in range(64):
  q=(lo+hi)/2
  if (q**idx).sum()<o.sum():lo=q
  else:hi=q
 v=np.r_[((hi+lo)/2)**idx,0.]
 assert abs(v.sum()-o.sum())<1.e-12
 return v
def kernels(P,P0):
 p,f,o=paths(P);p0,_,o0=paths(P0)
 return np.column_stack((p,p0,f,o,kernel(o),kernel(o0),o/o.sum(),kernel(geo(o))))
def values(P,S,ws,h):
 H=h+1
 p,p0,f,o,K,K0,M,G=ws.T
 rho=p.sum()
 v=np.eye(4)
 u=np.zeros((H,4));c=u.copy()
 for t in range(H):
  u[t]=np.einsum('ij,j->i',v[:,:2],P[:2,2])
  c[t]=np.einsum('ij,j->i',v[:,:2],P[:2,3])
  v=np.einsum('ij,jk->ik',v,P)
 e=c[-1]+u[-1];pi=P[:2,3]/P[:2,2:].sum(1)
 pool=S[:2,3].sum()/S[:2,2:].sum()
 agg=lambda x,k:np.einsum('ij,i->j',x[::-1],k[:H])
 out=np.column_stack((agg(u,p),agg(u,p0*rho/p0.sum()),agg(u,f*rho/f.sum()),u[-2]*rho,u[:-1].sum(0)*rho/44,u[-1],
   agg(c,K),agg(c,K0),agg(c,M),agg(c,o),agg(c,G),c[-1],
   c[-1],e*pool,v[:,3],c[0],c[-2],e,e*pi[0],e*pi[1]))
 assert np.isfinite(out).all() and out.min()>=-1.e-13 and out.max()<=1+1.e-12
 return out
def block(raw,days,verify=True):
 end=days[-1]+np.timedelta64(1,'D')
 ds,x=states(raw,end)
 q=ds.searchsorted(days)-1
 assert min(q)>=0 and (ds[q]<days).all()
 train=x[:q[0]+1]
 N,P0,M,S=est(train)
 if verify:
  for at in [0,-1]:
   table=raw[raw.date<pd.Timestamp(days[at])].copy()
   d0,x0=states(table,days[at])
   np.testing.assert_array_equal(ds[:q[at]+1],d0)
   np.testing.assert_array_equal(x[:q[at]+1],x0)
   if at==0:
    for m,n in zip(est(x0),(N,P0,M,S)):np.testing.assert_array_equal(m,n)
 kernel_list=np.stack([kernels(p,P0) for p in M])
 level={};X={}
 for h in H:
  a=np.stack([values(p,s,k,h) for p,s,k in zip(M,S,kernel_list)])
  level[h]=a
  graph=np.zeros((len(q),17,19))
  graph[:,:,:18]=a[np.arange(17),x[q],:18]
  graph[:,:,18]=1
  graph[x[q]<0]=0
  X[h]=graph
 return ds[q],x[q],N,P0,M,kernel_list,level,X
