"""K684. State at request time and calendar-labelled targets are separate."""
from core592 import BAD,H,NAMES
from types import SimpleNamespace
import numpy as np
import pandas as pd
def panel(raw):
 frame=raw.pivot(index='date',columns='ticker',values='rv').reindex(columns=NAMES).sort_index()
 dates=frame.index.to_numpy(dtype='datetime64[D]')
 present=np.zeros(frame.shape,bool)
 for i,n in enumerate(NAMES):
  sel=raw[raw.ticker==n].date.to_numpy(dtype='datetime64[D]')
  present[dates.searchsorted(sel),i]=True
 q=np.rint(frame.fillna(0.).to_numpy()*1e12).astype('i8')
 q[dates==BAD,NAMES.index('IRAO')]=0
 return dates,present,np.maximum(q,0)
def prior(dates,present,q):
 n=len(dates)
 sums=np.zeros((n+1,17),dtype='i8')
 recent=sums.copy()
 if n>=22:
  w=np.lib.stride_tricks.sliding_window_view(q,22,axis=0)
  sums[22:]=np.where((w>0).all(-1),w.sum(-1),0)
  recent[22:]=w[:,:,-5:].sum(-1)
 latest=np.vstack([np.zeros((1,17),dtype='i8'),q])
 states=np.full((n+1,17,3),np.nan)
 donors=np.zeros((n+1,17),int)
 for i in range(17):
  ids=np.delete(np.arange(17),i)
  S=np.ascontiguousarray(sums[:,ids]);valid=S>0
  donors[:,i]=(valid*(1<<ids)).sum(1)
  K=valid.sum(1);m=K>=8
  R=22*latest[:,ids]
  relative=np.where(valid,R/np.maximum(S,1),0.)
  shares=np.where(valid,recent[:,ids]/np.maximum(S,1),0.)
  states[m,i,0]=((R>S)&valid).sum(1)[m]/K[m]
  states[m,i,1]=np.square(relative[m]).sum(1)/relative[m].sum(1)**2
  states[m,i,2]=shares.sum(1)[m]/K[m]
 assert ((states[np.isfinite(states)]>=0)&(states[np.isfinite(states)]<=1)).all()
 return SimpleNamespace(d=dates,mask=present,q=q,sums=sums,X=states,donors=donors)
def targets(a,h):
 m=np.full(a.q.shape,np.nan);v=np.full(a.q.shape,-1,int)
 cnt=np.zeros_like(v)
 for i in range(17):
  axis=np.flatnonzero(a.mask[:,i])
  src=axis[:-h];end=axis[h:]
  v[src,i]=end
  ids=np.delete(np.arange(17),i)
  sums=a.sums[src][:,ids]
  levels=a.q[end][:,ids]
  seen=(sums>0)&(levels>0)
  k=seen.sum(1);ok=k>=8
  cnt[src,i]=k
  num=np.where(seen,levels/np.maximum(sums/22,1),0.).sum(1)
  m[src[ok],i]=num[ok]/k[ok]
 assert np.all(v[np.isfinite(m)]>=0)
 return v,m,cnt
def estimate(x,m,u):
 n=len(m)
 base=m.mean() if n else 1.
 z=np.maximum(m-1,0.)
 t0=z.mean() if n else 0.
 span=np.ptp(x) if n else 0.
 count=int((m>1).sum())
 f=np.tile([base,t0,t0,max(base-1,0.),t0,base],(len(u),1))
 valid=np.isfinite(u)
 if n>=22 and 0<count<n and span>1e-12 and valid.any():
  mat=1.-abs(u[valid,None]-x[None,:])+22./n
  norm=mat.sum(1)
  mu=(mat*m).sum(1)/norm
  tau=(mat*z).sum(1)/norm
  alt=np.maximum((mu/base)[:,None]*m-1,0.).mean(1)
  f[valid,:4]=np.column_stack([mu,tau,alt,np.maximum(mu-1.,0.)])
 tol=1e-12*(1+f[:,0])
 assert np.isfinite(f).all() and (f>=0).all()
 for k in (1,2):assert ((f[:,k]+tol>=f[:,3])&(f[:,k]<=f[:,0]+tol)).all()
 return f
def issue(a,h,cut,rows):
 v,m,cnt=targets(a,h)
 assert np.all(a.d[:cut]<a.d[cut]) if cut<len(a.d) else cut==len(a.d)
 out=np.zeros((3,len(rows),17,6));info=[]
 for i,nm in enumerate(NAMES):
  ok=(v[:,i]>=0)&(v[:,i]<cut)&np.isfinite(m[:,i])
  past=np.flatnonzero(ok);end=v[past,i];y=m[past,i]
  assert (past<end).all() and (end<cut).all()
  for j,channel in enumerate('SVA'):
   x=a.X[past,i,j]
   u=a.X[rows,i,j];active=np.isfinite(u)
   assert np.isfinite(x).all()
   f=estimate(x,y,u)
   out[j,:,i,:]=f
   dif=abs(f[active,1,None]-f[active,2:4]).max(0,initial=0)
   info.append(dict(ticker=nm,signal=channel,n=len(x),low=int((y<=1).sum()),high=int((y>1).sum()),xmin=x.min() if len(x) else 0.,xmax=x.max() if len(x) else 0.,ready=int(active.sum()),m0=f[0,5],t0=f[0,4],diffF=dif[0],diffP=dif[1],first=str(a.d[end.min()]) if len(x) else '',last=str(a.d[end.max()]) if len(x) else ''))
 return out,info
def labels(a,h,rows):
 v,m,cnt=targets(a,h)
 out=v[rows];keep=(out>=rows[0])&(out<=rows[-1])
 return np.where(keep,out,-1),np.where(keep,m[rows],np.nan),np.where(keep,cnt[rows],0)
def gate(tab):
 ok=[]
 for _,s in tab.groupby(['branch','signal','h']):
  q=s[s.block.str.contains('Q')].active
  out=s[~s.block.str.contains('Q')].active
  assert len(q) in (4,12) and len(out)==1
  ok.append(bool(q.sum()>=len(q)*.75 and out.iloc[0]))
 return len(ok)==18 and all(ok)
