"""K600 independent S01 path and RVI features."""
import numpy as np
import pandas as pd
from math import fsum,log
from core596 import replay,forecast,logf,base,axis,solve,H,NAMES,g,peers
DES={'W':(),'L':(9,),'E':(10,),'D':(11,),'T':(12,),'A':(12,13),'V':(12,13,14),'O':(12,13,15),'J':(9,11),'K':(9,11,12,13),'Q':(9,11,12,13,14)}
RULES=('B','XP')+tuple(DES)
def design(x,k):return x[...,list(range(9))+list(DES[k])]
def grid(frame):
 t=frame.begin.to_numpy('datetime64[ns]');end=frame.end.to_numpy('datetime64[ns]');p=frame.close.to_numpy(float)
 days=t.astype('datetime64[D]');slot=(t-days).astype('timedelta64[m]').astype(int)
 assert (end>=t).all() and (end.astype('datetime64[D]')==days).all() and len(np.unique(t))==len(t)
 assert np.isfinite(p).all() and (p>0).all()
 ok=(slot>=600)&(slot<=1100)&((slot%10)==0)&(t==days+slot.astype('timedelta64[m]'))&(end<t+np.timedelta64(10,'m'))
 ds,inv=np.unique(days[ok],return_inverse=True)
 matrix=np.full((len(ds),51),np.nan)
 matrix[inv,(slot[ok]-600)//10]=p[ok]
 return {k:x for k,x in zip(ds,matrix) if np.isfinite(x).all()}
def rvi(x):
 if len(x)!=51 or not np.isfinite(x).all() or np.min(x)<=0:raise ValueError('invalid RVI grid')
 l=2*np.log(x/100.)
 t=l[-1]-l[0]
 return l[-1],t,np.linalg.norm(np.diff(l)-t/50)
def signals(axes,c,dates,pan):
 first,hist,v,all_dates,rev=replay(axes,c)
 nt,n=len(dates),len(axes)
 meta=np.zeros((nt,n,4),int)
 xp=np.zeros((nt,n,3));B=np.empty((nt,n));t=np.empty((nt,n),int)
 path=np.full((len(all_dates),n),np.nan)
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(dates)
  e=d[idx-2];u=d[idx-1]
  why=idx-first[i]
  state=hist[np.maximum(0,why),:,i].T
  B[:,i],t[:,i]=np.array([base(y[:a]) for a in idx]).T
  for j,h in enumerate(H):xp[:,i,j]=np.where(why>=0,forecast(state,v[i],h),B[:,i])
  meta[:,i,0]=e.astype(int);meta[:,i,1]=u.astype(int)
  count=len(d)-first[i]
  if count>0:
   trajectory=hist[1:count+1,:,i].T
   avg=np.average([forecast(trajectory,v[i],k) for k in range(22)],axis=0)
   path[all_dates.searchsorted(d[first[i]:]),i]=avg
 X=np.full((nt,n,16),np.nan);log_index={d:rvi(x) for d,x in pan.items() if d<dates[-1]}
 for j,s in enumerate(dates):
  ss=int(s.astype(int))
  for i in range(n):
   ee,uu=meta[j,i,:2]
   e,u=np.datetime64(int(ee),'D'),np.datetime64(int(uu),'D')
   assert e<u<s
   ie,iu=all_dates.searchsorted([e,u])
   pair=rev[[ie,iu]]
   if not np.isfinite(pair[:,i]).all():continue
   keep,mask=peers(pair,i);cnt=int(keep.sum())
   meta[j,i,2:]=[mask,cnt]
   if cnt<12 or e not in log_index or u not in log_index:continue
   me=fsum(path[ie,keep])/cnt;mu=fsum(path[iu,keep])/cnt
   assert min(me,mu)>0
   A=np.median(np.abs(pair[1,keep,2]))
   own=hist[axes[i][0].searchsorted(s)-first[i],:,i]
   short=logf(own,v[i],1);long=logf(own,v[i],23)
   lu,tu,vu=log_index[u];le,te,ve=log_index[e]
   zu=lu-log(252*mu);ze=le-log(252*me)
   vec=np.array([log(1e4*mu),log(mu/me),A,short-long,long-log(mu),uu-ee,ss-uu,zu,ze,zu-ze,tu,abs(tu)])
   X[j,i]=[1.,cnt/16.,*g(vec),vu/(.1+vu),ve/(.1+ve)]
 return X,meta,xp,B,t
def archive(axes,dates,pack,h):
 X,meta,xp,B,t=pack
 result=[]
 for i,(d,y) in enumerate(axes):
  ids=d.searchsorted(dates);j=np.flatnonzero((ids+h<len(d))&np.isfinite(X[:,i,0]))
  rows=j[(d[ids[j]]==dates[j])&np.isfinite(y[ids[j]])&np.isfinite(y[ids[j]+h])]
  v=d[ids[rows]+h]
  assert (dates[rows].astype('datetime64[M]').astype(int)//3==v.astype('datetime64[M]').astype(int)//3).all()
  result.append((X[rows,i],y[ids[rows]+h]/xp[rows,i,H.index(h)],v))
 return result
def gains(y,F,G):
 use=y>0;assert (use.sum(0)>0).all()
 wg=1/(17*use.sum(0))
 up=use&(G-F>1e-14+1e-10*abs(F))
 false=up&(y<=F)
 a=np.where(use,y*(1/F-1/G)*wg,0.)
 b=np.where(use,np.log(F/G)*wg,0.)
 return a,b,up,false
