"""K612 independent pooled regression and profile alignment."""
from core608 import axis,signals,COL,grid,H,NAMES,g,gains
from math import fsum
import numpy as np
import hashlib
RULES=['B','XP']+[a+b for a in 'NSJ' for b in 'RAFPCUE']
def decode(data,rows):
 assert len(data)==sum(17*8*int(r.days) for r in rows)
 pos=0
 for r in rows:
  chunk=data[pos:pos+int(r.days)*136]
  assert hashlib.sha256(chunk).hexdigest()==r.sha256
  pos+=len(chunk)
 return pos
def collect(axes,dates,pack,h):
 by_v={};rows=[]
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(dates)
  for j in np.flatnonzero(idx+h<len(ds)):
   loc=idx[j]
   if ds[loc]!=dates[j]:continue
   v=ds[loc+h];s=dates[j]
   assert s<v<=dates[-1] and int(s.astype('datetime64[M]').astype(int))//3==int(v.astype('datetime64[M]').astype(int))//3
   z=y[loc+h]/pack[2][j,i,H.index(h)]
   if z>0:by_v.setdefault(v,{})[i]=(s,z)
   if z>=0 and pack[7][j,i]:rows.append((s,v,j,i,z))
 return by_v,rows
def profile(memory,c):
 assert all(v<c and all(s<v and z>0 for s,z in part.values()) for v,part in memory.items())
 dates=sorted(v for v,part in memory.items() if len(part)==17)[-22:]
 if len(dates)<22:return dates,None,None
 E=np.log([[memory[v][i][1] for i in range(17)] for v in dates])
 dev=E-np.median(E,axis=0)
 raw=np.zeros((17,3))
 raw[:,0]=np.median(abs(dev),axis=0)
 raw[:,2]=(dev**3).mean(axis=0)
 for i in range(17):
  x=E[:,i];y=np.array([fsum(np.delete(row,i))/16 for row in E])
  if min(np.ptp(x),np.ptp(y))==0:continue
  left=x-x.mean();right=y-y.mean()
  raw[i,1]=fsum(left*right)/np.sqrt(fsum(left**2)*fsum(right**2))
 return dates,raw,g(raw-np.median(raw,axis=0))
def design(pack,a):
 n,m=pack[7].shape
 if a is None:return np.zeros((n,m,9))
 fields=pack[0][:,:,[COL.index(k) for k in ('Dx','Do','De')]]
 return np.concatenate([fields,np.broadcast_to(np.column_stack((a,np.roll(a,-1,axis=0))),(n,m,6))],axis=2)*pack[7][:,:,None]
def regressors(X,rule):
 k='NSJ'.index(rule[0]);f=rule[1]
 a=X[...,k+(6 if f=='C' else 3)]
 z=X[...,{'U':1,'E':2}.get(f,0)]
 return np.stack({'F':(z,),'P':(a,),'A':(z,a)}.get(f,(z,a,z*a)),axis=-1)
def optimize(X,y,weights,active):
 b=np.zeros(X.shape[1])
 if len(y)==0:return b,0,0.
 S=np.linalg.svd(X,compute_uv=False)
 rank=int((S>S[0]*1e-10).sum())
 if not active:return b,rank,0.
 for _ in range(100):
  pred=np.einsum('ij,j->i',X,b)
  a=weights*y*np.exp(-pred)
  grad=22*b+np.einsum('ij,i->j',X,weights-a)
  H=np.einsum('ij,ik,i->jk',X,X,a)+22*np.eye(len(b))
  err=np.linalg.norm(grad)
  if err<=1e-12:return b,rank,err
  delta=np.linalg.solve(H,grad)
  r=np.einsum('ij,j->i',X,delta)
  step=1.
  while err>1e-4:
   if step*max(r)<650:
    cost=fsum(a*np.expm1(step*r)-weights*step*r)+11*step*fsum(delta*(step*delta-2*b))
    if cost<=-.01*step*fsum(delta*grad):break
   step/=2
   assert step>1e-18
  b-=delta*step
 raise AssertionError(('Newton',len(y),err))
def train(prior,c,meta,params):
 if prior:
  starts,ends,X,y=map(np.concatenate,zip(*prior))
 else:starts=ends=np.array([],dtype='datetime64[D]');X=np.empty((0,9));y=np.empty(0)
 assert (ends<c).all() and (starts<ends).all()
 keys,idx,n=np.unique(starts,return_inverse=True,return_counts=True)
 w=1/n[idx]
 assert abs(fsum(w)-len(keys))<1e-11
 beta={}
 for r in RULES[2:]:
  b,rank,err=optimize(regressors(X,r),y,w,len(keys)>=22)
  beta[r]=b
  if params is not None:
   params.append(dict(**meta,rule=r,n=len(y),dates=len(keys),last=str(max(ends)) if len(y) else None,rank=rank,grad=err,**{'b'+str(k):b[k] if k<len(b) else 0. for k in range(3)}))
 return beta
def insert(memory,prior,axes,days,pack,X,h,ready):
 obs,rows=collect(axes,days,pack,h)
 assert not set(obs).intersection(memory)
 memory.update(obs)
 if ready and rows:
  starts,ends,j,i,y=map(np.asarray,zip(*rows))
  prior.append((starts,ends,X[j,i],y))
 return obs,rows
def forecast(X,xp,B,beta):
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',regressors(X,r),beta[r])) for r in RULES[2:]],axis=-1)
