"""K614 personal loadings on common repricing. Independent implementation."""
from core608 import axis,signals,COL,grid,H,NAMES,g,gains,FIELDS
from core609 import optimize,decode
from math import fsum
import numpy as np
RULES=['B','XP']+[a+b for a in 'BAV' for b in 'RFLCUEG']
def project(E):
 center=lambda x:x-x.mean(axis=0)
 M=E.mean(axis=1)
 r=E-M[:,None]
 Q=np.sqrt(np.mean(r*r,axis=1))
 X=center(g(np.column_stack([M,abs(M),Q])))
 gram=np.eye(3)+np.einsum('ij,ik->jk',X,X)
 rhs=np.einsum('ij,ik->jk',X,r)
 T=np.linalg.solve(gram,rhs)
 assert np.max(abs(np.einsum('ij,jk->ik',gram,T)-rhs))<1.e-10
 return center(g(np.column_stack([E.mean(0),T.T])))
def ready(pack):
 trio=pack[5]
 masks=np.array([(1<<17)-1-(1<<j) for j in range(17)])
 return pack[7].all(1)&(trio==trio[:,:1]).all((1,2))&(pack[1]==masks).all(1)
def build(E,X):
 shared=X[:,[COL.index(k) for k in ('Dx','Do','De')]].mean(0)
 return np.column_stack((np.ones(17),project(E),np.broadcast_to(shared,(17,3))))
def sequence(axes,days,pack,h,mem,blk):
 obs=[];valid={}
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  j=days.searchsorted(ds[ids[:-h]])
  assert np.array_equal(days[j],ds[ids[:-h]])
  target=y[ids[h:]]
  z=target/pack[2][j,i,H.index(h)]
  for jj,v,zz in zip(j,ds[ids[h:]],z):
   if zz>=0:obs.append((jj,i,v,zz))
   if zz>0:valid.setdefault(v,{})[i]=zz
 past=mem+[(v,blk,np.log([r[k] for k in range(17)])) for v,r in sorted(valid.items()) if len(r)==17]
 q=np.array([v for v,_,_ in past],dtype='datetime64[D]')
 assert (np.diff(q)>np.timedelta64(0,'D')).all()
 X=np.zeros((len(days),17,8))
 intervals=[];ok=ready(pack)
 for j,stop in enumerate(q.searchsorted(days)):
  cut=past[max(0,stop-22):stop]
  if len(cut)==22 and ok[j]:X[j]=build(np.array([a for _,_,a in cut]),pack[0][j])
  if cut:assert cut[-1][0]<days[j]
  intervals.append((len(cut),str(cut[0][0]) if cut else '',str(cut[-1][0]) if cut else '',len(set(x[1] for x in cut))))
 training=[(days[j],v,X[j,i],zz,X[j,(i+1)%17]) for j,i,v,zz in obs if X[j,i,0]]
 return X,intervals,past[-22:],training
def regressors(X,rule,donor):
 j="BAV".index(rule[0])+2
 z=rule[1]
 w=X[...,1];k=X[...,j]
 news=X[...,{"U":6,"E":7}.get(z,5)]
 if j==3:news=np.abs(news)
 it=(donor[...,j] if z=="C" else k)*news
 return np.stack({"F":(w,k),"L":(w,),"G":(w,k,it,news)}.get(z,(w,k,it)),axis=-1)
def train(rows,c,meta,params):
 if rows:
  s,v,x,y,peer=map(np.asarray,zip(*rows))
  assert (s<v).all() and (v<c).all()
 else:
  s=v=np.array([],dtype='datetime64[D]');x=peer=np.empty((0,8));y=np.empty(0)
 distinct,idx,n=np.unique(s,return_inverse=True,return_counts=True)
 w=1/n[idx]
 beta={}
 for rule in RULES[2:]:
  b,rank,err=optimize(regressors(x,rule,peer),y,w,len(n)>=22);beta[rule]=b
  if params is not None:params.append(dict(**meta,rule=rule,n=len(y),dates=len(n),last=str(v.max()) if len(v) else '',rank=rank,grad=err,**{'b'+str(k):b[k] if k<len(b) else 0. for k in range(4)}))
 return beta
def forecast(X,xp,B,beta):
 peer=np.roll(X,-1,axis=1)
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',regressors(X,r,peer),beta[r])) for r in RULES[2:]],axis=-1)
