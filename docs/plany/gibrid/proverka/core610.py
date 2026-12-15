"""K613 independently constructed dynamic profiles."""
from core601 import signals,H,NAMES,gains
from core596 import axis,g
from core609 import optimize,decode
from math import fsum
import numpy as np
RULES=['B','XP']+[a+b for a in 'PDH' for b in 'RAFCUL']
t0=np.arange(22)-10.5
step=np.sign(t0)*.5
step-=t0*(step*t0).sum()/(t0*t0).sum()
step/=np.linalg.norm(step)
perm=np.arange(22).reshape((2,11)).T.ravel()
def A(x,y):
 return (x*y).sum(0)/21-((x[1::2]-x[::2])*(y[1::2]-y[::2])).sum(0)/22
def unit(x,t):return np.divide(x,t,out=np.zeros_like(x),where=t>1e-12)
def build(E):
 M=(E.sum(1,keepdims=True)-E)/16
 e=E-E.mean(0);m=M-M.mean(0)
 se=np.sqrt((e**2).sum(0)/21);sm=np.sqrt((m**2).sum(0)/21)
 sr=np.sqrt(((e-m)**2).sum(0)/21)
 def funcs(x,y):
  p=unit(unit(A(x,x),se),se)
  b=unit((x*step[:,None]).sum(0),se)
  h=unit(unit(A(x-y,y),sr),sm)
  return p,b,np.where(se<=1e-12,0,b*b-1),h
 p,b,d,h=funcs(e,m)
 pp,_,dd,hh=funcs(e[perm],m[perm])
 return np.column_stack((np.ones(17),g(np.stack((E.mean(0),se,M.mean(0),e[-1],p,pp,b,d,dd,m[-1],h,hh),axis=-1))))
def sequence(axes,days,pack,h,mem,blk):
 obs=[];valid={}
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  j=days.searchsorted(ds[ids[:-h]])
  assert np.array_equal(days[j],ds[ids[:-h]])
  target=y[ids[h:]]
  z=target/pack[1][j,i,H.index(h)]
  for jj,v,zz in zip(j,ds[ids[h:]],z):
   if zz>=0:obs.append((jj,i,v,zz))
   if zz>0:valid.setdefault(v,{})[i]=zz
 past=mem+[(v,blk,np.log([r[k] for k in range(17)])) for v,r in sorted(valid.items()) if len(r)==17]
 q=np.array([v for v,_,_ in past],dtype='datetime64[D]')
 assert (np.diff(q)>np.timedelta64(0,'D')).all()
 X=np.zeros((len(days),17,13))
 intervals=[]
 for j,stop in enumerate(q.searchsorted(days)):
  cut=past[max(0,stop-22):stop]
  if len(cut)==22:X[j]=build(np.array([a for _,_,a in cut]))
  if cut:assert cut[-1][0]<days[j]
  intervals.append((len(cut),str(cut[0][0]) if cut else '',str(cut[-1][0]) if cut else '',len(set(x[1] for x in cut))))
 training=[(days[j],v,X[j,i],zz,X[j,(i+1)%17]) for j,i,v,zz in obs if X[j,i,0]]
 return X,intervals,past[-22:],training
def regressors(X,rule,donor):
 k='PDH'.index(rule[0])*3+4
 z=rule[1];a=X[...,k]
 if z=='L':return X[...,1:4]
 if z=='F':return X[...,[1,2,3,k]]
 if z=='A':return X[...,[1,2,3,k,k+1]]
 v=donor[...,k+1] if z=='C' else X[...,k+1+int(z=='U')]
 return np.concatenate((X[...,1:4],np.stack((a,v,a*v),axis=-1)),axis=-1)
def train(rows,c,meta,params):
 if rows:
  s,v,x,y,peer=map(np.asarray,zip(*rows))
  assert (s<v).all() and (v<c).all()
 else:
  s=v=np.array([],dtype='datetime64[D]');x=peer=np.empty((0,13));y=np.empty(0)
 distinct,idx,n=np.unique(s,return_inverse=True,return_counts=True)
 w=1/n[idx]
 beta={}
 for rule in RULES[2:]:
  b,rank,err=optimize(regressors(x,rule,peer),y,w,len(n)>=22);beta[rule]=b
  if params is not None:params.append(dict(**meta,rule=rule,n=len(y),dates=len(n),last=str(v.max()) if len(v) else '',rank=rank,grad=err,**{'b'+str(k):b[k] if k<len(b) else 0. for k in range(6)}))
 return beta
def forecast(X,xp,B,beta):
 peer=np.roll(X,-1,axis=1)
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',regressors(X,r,peer),beta[r])) for r in RULES[2:]],axis=-1)
