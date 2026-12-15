"""K599 own implementation. Fixed-parameter XP histories and conditional revisions."""
from core592 import axis,NAMES,H,base,fit,pool,step,forecast,PHI
import numpy as np
from math import fsum,log
from scipy.linalg import solve_triangular
from statistics import median
import warnings
DES={'W':(), 'P':(9,), 'Z':(10,), 'D':(11,), 'PE':(12,), 'ZE':(13,), 'DE':(14,), 'A':(15,), 'J':(9,10),'K':(9,10,11)}
RULES=('B','XP')+tuple(a+k for a in ('R','Y') for k in DES)

def logf(st,v,h):
 l,z,p,r,t=st;g=PHI**h
 return l+z*g+.5*(p+2*g*r+(t-v)*g*g)
def replay(axes,c):
 stops=[d.searchsorted(c) for d,y in axes]
 pdyn,_=pool([fit(y[:j]) for (_,y),j in zip(axes,stops)])
 q,v=pdyn[:,2,:2].T
 start=[];n=len(axes)
 st=np.zeros((5,n));st[2]=1/22;st[4]=v
 for i,((d,y),end) in enumerate(zip(axes,stops)):
  ix=np.flatnonzero(y[:end]>0)[:22]
  start.append(ix[-1]+1 if len(ix)==22 else len(y)+1)
  if len(ix)==22:st[0,i]=log(fsum(y[ix])/22)-1/44
 total=max([0]+[len(y)-a for a,(d,y) in zip(start,axes)])
 Y=np.full((total,n),np.nan)
 for i,(a,(d,y)) in enumerate(zip(start,axes)):Y[:len(y[a:]),i]=y[a:]
 hist=np.empty((total+1,5,n));hist[0]=st
 for j,row in enumerate(Y):hist[j+1]=step(hist[j],q,v,row)
 L=hist[:,0]+.5*hist[:,2];p=np.diff(L,axis=0)
 prev=hist[:-1].transpose(1,0,2);new=hist[1:].transpose(1,0,2)
 a=logf(new,v,1)-logf(prev,v,2)
 all_dates=np.unique(np.concatenate([d for d,y in axes]))
 revisions=np.full((len(all_dates),n,3),np.nan)
 for i,((d,y),first) in enumerate(zip(axes,start)):
  ok=np.flatnonzero(np.isfinite(y[first:]))
  revisions[all_dates.searchsorted(d[first:][ok]),i]=np.stack((p[ok,i],a[ok,i]-p[ok,i],a[ok,i]),axis=1)
 return np.array(start),hist,v,all_dates,revisions

def g(x):return x/(1+abs(x))
def median_stats(ar):
 p,z,a=ar.T
 mid=np.median(a)
 return np.array([np.median(p),np.median(z),np.median(abs(a-mid)),np.median(abs(a))])
def peers(R,i):
 keep=np.isfinite(R[:, :, 0]).all(axis=0)
 keep[i]=False
 return keep,sum(1<<int(b) for b in np.flatnonzero(keep))
def signals(axes,c,dates):
 start,hist,v,all_dates,rev=replay(axes,c)
 nt,n=len(dates),len(axes)
 raw=np.full((nt,n,16),np.nan)
 meta=np.empty((nt,n,4),int)
 xp=np.zeros((nt,n,3));B=np.empty((nt,n));t=np.empty((nt,n),int)
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(dates)
  assert (idx>=2).all()
  e=d[idx-2];u=d[idx-1]
  why=idx-start[i]
  state=hist[np.maximum(0,why),:,i].T
  B[:,i],t[:,i]=np.array([base(y[:a]) for a in idx]).T
  for j,h in enumerate(H):xp[:,i,j]=np.where(why>=0,forecast(state,v[i],h),B[:,i])
  slope=logf(state,v[i],1)-logf(state,v[i],23)
  eix,uix=all_dates.searchsorted(e),all_dates.searchsorted(u)
  for j,du in enumerate(zip(eix,uix)):
   pair=rev[list(du)]
   use,mask=peers(pair,i);count=use.sum()
   meta[j,i]=[int(e[j].astype(int)),int(u[j].astype(int)),mask,count]
   if count<12 or not np.isfinite(pair[:,i]).all():continue
   old=median_stats(pair[0,use]);now=median_stats(pair[1,use])
   raw[j,i]=[1.,*pair[0,i,:2],*pair[1,i,:2],slope[j],count/16.,int((u[j]-e[j]).astype(int)),int((dates[j]-u[j]).astype(int)),*now[:3],*old[:3],now[3]]
 X=g(raw);X[:,:,[0,6]]=raw[:,:,[0,6]]
 return X,raw,meta,xp,B,t,(hist,v,start)
def labels(axes,dates,xp,archive,h):
 hist,v,start=archive
 n=len(axes)
 rv=np.full((len(dates),n),np.nan);R=rv.copy()
 tp=np.full_like(rv,np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(d,y) in enumerate(axes):
  j=d.searchsorted(dates)
  used=np.flatnonzero(j+h<len(d))
  rows=used[(dates[used]==d[j[used]])&(d[j[used]+h]<=dates[-1])]
  at=j[rows]
  rv[rows,i]=y[at+h];tp[rows,i]=d[at+h]
  ok=np.isfinite(y[at])&(at>=start[i])
  after=hist[at[ok]-start[i]+1,:,i].T
  R[rows[ok],i]=forecast(after,v[i],h-1)/xp[rows[ok],i]
 return rv,tp,R
def design(X,key):return X[...,list(range(9))+list(DES[key])]
def solve(X,y):
 n,d=X.shape
 b=np.zeros(d)
 if n==0:return b,0,np.nan
 sv=np.linalg.svd(X,compute_uv=False)
 rank=int((sv>1e-10*sv[0]).sum())
 if n<22:return b,rank,np.nan
 assert (y>=0).all() and np.isfinite(y).all() and np.isfinite(X).all()
 def predict(b):return np.einsum('ij,j->i',X,b)
 for it in range(100):
  u=predict(b)
  w=y*np.exp(-u)
  grad=np.einsum('ij,i->j',X,1-w)+22*b
  norm=np.linalg.norm(grad)
  if norm<=1e-11 or (it>=40 and norm<=1e-9):return b,rank,norm
  A=np.einsum('ij,ik->jk',X,w[:,None]*X)+22*np.eye(d)
  L=np.linalg.cholesky(A)
  delta=solve_triangular(L.T,solve_triangular(L,grad,lower=True))
  if norm>1e-4:
   r=predict(delta)
   # Stable exact change in objective at b−delta, with backtracking.
   for power in range(64):
    size=2.**(-power)
    if max(r)*size>=600:continue
    cost=fsum(w*np.expm1(size*r)-size*r)-22*size*np.dot(b,delta)+11*size*size*np.dot(delta,delta)
    if cost<=-.01*size*np.dot(grad,delta):break
   else:raise ArithmeticError('line search failed')
   delta*=size
  b-=delta
 raise ArithmeticError((n,norm))
def gains(rb,rm,R,Y):
 price=1/rb-1/rm;offset=np.log(rb/rm);valid=np.isfinite(R)
 e=Y*price+offset
 r=np.where(valid,R*price+offset,0)
 resid=np.where(valid,(Y-R)*price,0)
 missing=np.where(valid,0,e)
 return e,r,resid,missing
