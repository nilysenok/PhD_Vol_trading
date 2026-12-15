"""K615 independent rolling positions."""
from core601 import signals,H,NAMES,gains
from core596 import axis,g
from core609 import optimize,decode
from math import fsum
import numpy as np
RULES=['B','XP']+[a+b for a in 'RJH' for b in 'RFLCUG']
def common(axes):
 d=axes[0][0][axes[0][1]>0]
 for days,y in axes[1:]:d=np.intersect1d(d,days[y>0],assume_unique=True)
 return d
def support(axes,dates,h):
 out=[]
 ready=common(axes).searchsorted(dates)>=44
 for ds,y in axes:
  ix=np.flatnonzero((ds>=dates[0])&(ds<=dates[-1]))
  for k,v in zip(ix[:-h],ix[h:]):
   j=dates.searchsorted(ds[k])
   if ready[j] and y[v]>=0:out.append((dates[j],y[v]>0))
 return len({s for s,p in out}),len(out),sum(int(p) for s,p in out)
def gate(flags):
 if len(flags) not in (4,12) or 4*sum(flags)<3*len(flags):raise ValueError('insufficient supported quarters')
def values(Y):
 a=np.log(Y/Y.mean(1,keepdims=True))
 delta=Y[:,:,None]-Y[:,None,:]
 rank=.5+np.sign(delta).sum(2)/32
 h=np.empty_like(Y)
 for i in range(17):
  others=np.delete(Y,i,axis=1)
  h[:,i]=(16*(others**2).sum(1)/others.sum(1)**2-1)/15
 return a,rank,h
def center(x):return x-x.mean(0)
def channels(a,b,h):
 q=a[22:].mean(0);d=q-a[:22].mean(0)
 v=a[22:]-q
 pick=(abs(v)>=abs(v).max(0)-1.e-12).argmax(0)
 focus=v[pick,np.arange(17)]
 move=b[22:].mean(0)-b[:22].mean(0)
 concentration=h[22:].mean(0)-h[:22].mean(0)
 raw=np.stack([move,focus,concentration*g(d)],axis=1)
 check=np.stack([abs(move),abs(focus),concentration],axis=1)
 return q,d,center(g(raw)),center(g(check))
def features(axes,dates,pack):
 q=common(axes);cut=q.searchsorted(dates)
 Y=np.column_stack([y[ds.searchsorted(q)] for ds,y in axes])
 a,b,h=values(Y)
 out=np.zeros((len(dates),17,13,3))
 win=[]
 for j,end in enumerate(cut):
  if end<44:win.append(('','',''));continue
  w=np.arange(end-44,end)
  win.append(tuple(map(str,q[w[[0,22,-1]]])))
  assert q[w[-1]]<dates[j]
  odd=w.reshape((22,2)).T.ravel()
  late,d,K,D=channels(a[w],b[w],h[w])
  kp=channels(a[odd],b[odd],h[odd])[2]
  xp=pack[1][j]
  out[j,:,0,:]=1.
  out[j,:,1,:]=center(g(np.log(xp/xp.mean(0))))
  out[j,:,2,:]=center(g(late))[:,None]
  out[j,:,3,:]=center(g(d))[:,None]
  out[j,:,4:,:]=np.stack([K,D,kp],axis=2).reshape(17,9,1)
 return out,win
def archive(axes,dates,h,X,xp):
 rows=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=dates[0])&(ds<=dates[-1]))
  for k,v in zip(ids[:-h],ids[h:]):
   j=dates.searchsorted(ds[k])
   if X[j,i,0] and y[v]>=0:
    rows.append((ds[k],ds[v],X[j,i],y[v]/xp[j,i],X[j,(i+1)%17]))
 return rows
def regressors(X,rule,donor):
 k='RJH'.index(rule[0])*3+4
 z=rule[1]
 if z=='L':return X[...,1:4]
 if z=='F':return X[...,[1,2,3,k+1]]
 v=donor[...,k] if z=='C' else X[...,k+2*int(z=='U')]
 f=np.concatenate([X[...,[1,2,3,k+1]],v[...,None]],axis=-1)
 if z=='G':f=np.concatenate((f,X[...,:1]),axis=-1)
 return f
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
