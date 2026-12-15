"""K601 own independent reconstruction using verified K600 conventions."""
from core597 import grid,rvi,peers,forecast,replay,logf,g,base,gains,NAMES,H,axis
import numpy as np
from math import fsum,log
from scipy.optimize import brentq
N=23
COORD=(2,6,23)
VARS=dict(M=9,E=10,R=11,U=14,S=11,P=11,C=14,H=14,T=12,O=15)
RULES=('B','XP',*VARS,'MS','MC')
A=np.array([(12-k)/11 for k in range(1,24)])
BEND=A*A-4/11
PERM=np.array([i for k in range(11) for i in [k,k+12]]+[11])
TILT={'S':A,'T':A,'P':A[PERM],'C':BEND,'O':BEND,'H':BEND[PERM]}
def signals(axes,c,dates,pan):
 first,hist,v,all_dates,rev=replay(axes,c)
 nt,n=len(dates),len(axes)
 meta=np.zeros((nt,n,4),int)
 xp=np.zeros((nt,n,N));B=np.empty((nt,n));t=np.empty((nt,n),int)
 path=np.full((len(all_dates),n),np.nan)
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(dates)
  e=d[idx-2];u=d[idx-1]
  why=idx-first[i]
  state=hist[np.maximum(0,why),:,i].T
  B[:,i],t[:,i]=np.array([base(y[:a]) for a in idx]).T
  for h in range(N):xp[:,i,h]=np.where(why>=0,forecast(state,v[i],h),B[:,i])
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
def archive(axes,dates,pack):
 X,meta,xp,B,t=pack
 result=[]
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(dates)
  r=np.flatnonzero((idx+N<=len(d))&np.isfinite(X[:,i,0]))
  r=r[d[idx[r]]==dates[r]]
  labels=idx[r,None]+np.arange(N)
  ok=np.isfinite(y[labels]).all(1)&(y[labels]>=0).all(1)
  end=d[labels[:,-1]]
  ok&=(dates[r].astype('datetime64[M]').astype(int)//3==end.astype('datetime64[M]').astype(int)//3)
  result.append((X[r[ok],i],xp[r[ok],i],y[labels[ok]],end[ok]))
 return result

def probabilities(f,x,b,a):
 z=np.log(f)+(x*b)[...,None]*a
 z-=np.max(z,axis=-1,keepdims=True)
 u=np.exp(z)
 return u/np.sum(u,axis=-1,keepdims=True)
def objective(x,f,y,a):
 A=f.sum(1);ratio=y.sum(1)/A
 if a is None:
  def moment(b):
   r=ratio*np.exp(-b*x)
   return fsum(x*(1-r))+22*b,fsum(x*x*r)+22
  return moment
 target=(y*a).sum(1)/A
 def shape(b):
  p=probabilities(f,x,b,a)
  mean=(p*a).sum(1)
  var=(p*(a-mean[:,None])**2).sum(1)
  return fsum(x*(ratio*mean-target))+22*b,fsum(x*x*ratio*var)+22
 return shape

def fit(x,f,y,a):
 if len(x)<22 or not np.any(x):return 0.,np.nan
 fn=objective(x,f,y,a)
 b0=fn(0.)[0]
 if b0==0:return 0.,0.
 d=-np.sign(b0)
 while np.sign(fn(d)[0])==np.sign(b0):d*=2
 b=brentq(lambda z:fn(z)[0],min(0,d),max(0,d),xtol=1e-16,rtol=1e-15)
 r,curv=fn(b)
 assert np.isfinite(b) and abs(r)<=1e-9 and curv>=22
 return b,abs(r)

def apply(f,x,b,a):
 u=x*b
 if a is None:return f*np.exp(u[...,None])
 pi=probabilities(f,x,b,a)
 total=f.sum(-1)
 z=np.where((u==0)[...,None],f,pi*total[...,None])
 assert np.all(abs(z.sum(-1)-total)<=1e-14+1e-10*total)
 return z
def paths(X,xp,coef):
 out={}
 for k,j in VARS.items():
  val=apply(xp,np.nan_to_num(X[:,:,j]),coef[k],TILT.get(k))
  assert np.isfinite(val).all() and (val>0).all()
  out[k]=val
 return out
def levels(B,xp,out,h):
 j=h
 d={k:v[:,:,j] for k,v in out.items()}
 ratio=d['M']/xp[:,:,j]
 return np.stack((B,xp[:,:,j],*d.values(),d['S']*ratio,d['C']*ratio),axis=2)
def interact(y,f,g,k,joint):
 u=f/g-1;v=f/k-1
 G=lambda w:y*(1/f-1/w)+np.log(f/w)
 cross=-y/f*u*v
 np.testing.assert_allclose(G(joint),G(g)+G(k)+cross,rtol=1e-11,atol=1e-12)
 return cross
