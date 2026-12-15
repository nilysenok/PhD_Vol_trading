"""K608 independent midpoint transitions, frozen origin and direct class check."""
from core603 import signals,flags,NAMES,H,gains,labels,codes
from core596 import replay,logf
from math import fsum,sqrt
import numpy as np
RULES=['B','XP']+[m+s for m in 'FRL' for s in 'AOTUE']
def midpoint(axes,cut,dates):
 assert dates[0]>=cut
 first,path,v,*_=replay(axes,cut)
 out=np.zeros((len(dates),17,3))
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(dates)-first[i]
  assert (idx>=0).all()
  st=path[idx,:,i].T
  for col,h in enumerate(H):out[:,i,col]=np.exp(logf(st,v[i],(h+1)//2))
 return out
def outcomes(axes,dates,pack,X,h,mid):
 closed=[(d[d<=dates[-1]],y[d<=dates[-1]]) for d,y in axes]
 data=labels(closed,dates,pack,X,h)
 result=[]
 for i,(s,v,z,k) in enumerate(data):
  d,y=axes[i]
  start=d.searchsorted(s);half=start+(h+1)//2-1
  assert (d[start+h]==v).all() and (s<=d[half]).all() and (d[half]<v).all()
  f=mid[dates.searchsorted(s),i,H.index(h)]
  observed=y[half]
  midflag=np.where(np.isfinite(observed),(observed/f>1).astype(int),-1)
  endflag=(z>1.).astype(int)
  result.append((s,v,z,k,d[half],observed,f,midflag,endflag))
 return result
def feature(k,signal):
 a=(k>>2)&1;w=k&1
 return np.where(k<0,-1,dict(F=a^w,R=a,L=w)[signal])
def transition(t):
 lo,hi=t.sum(axis=1)
 return np.array([hi,t[1,1]/hi,t[0,1]/lo])
def estimate(z,x,mid,final,sig):
 good=mid>=0
 y=z[good];x=x[good];Hlabel=mid[good];D=final[good]
 assert np.array_equal(y>1.,D==1)
 n=len(y);mass=sqrt(max(1,n))
 counts=np.bincount((4*x+2*Hlabel+D).astype(int),minlength=8).reshape((2,2,2))
 all0=counts.sum(0)
 center=(all0+.5)/(n+2.)
 stats=dict(n=n,mass=mass)
 q,r,l=transition(center)
 p=center[:,1].sum()
 a=(fsum(y[D==0])+.5)/(1+(D==0).sum())
 b=(fsum(y[D==1])+2.)/(1+(D==1).sum())
 ref=a+(b-a)*p
 supports=counts.sum((1,2))
 ready=bool(n>=22 and supports.min()>0 and all0.sum(0).min()>0 and all0.sum(1).min()>0)
 stats.update(q=q,r=r,l=l,a=a,b=b,ready=ready,nh=int((Hlabel==1).sum()),nd=int(D.sum()))
 info=[];levels=[];err=0.
 for j,mat in enumerate(counts):
  nx=mat.sum()
  table=(mat+mass*center)/(nx+mass)
  qx,rx,lx=transition(table)
  allprob=qx*rx+(1.-qx)*lx
  direct=(mat[:,1].sum()+mass*p)/(nx+mass)
  err=max(err,abs(direct-allprob))
  assert err<=1.e-12
  if sig=='F':act,alt=qx*r+(1-qx)*l,q*rx+(1-q)*lx
  if sig=='R':act,alt=q*rx+(1-q)*l,q*r+(1-q)*lx
  if sig=='L':alt,act=q*rx+(1-q)*l,q*r+(1-q)*lx
  if sig=='F':assert abs(act-p-(qx-q)*(r-l))<1.e-13
  U=(fsum(y[x==j])+mass*ref)/(nx+mass)
  raw=[a+(b-a)*prob for prob in [act,alt,allprob]]+[U]
  info.append(dict(x=j,nx=nx,qx=qx,rx=rx,lx=lx,prob=act,alt=alt,full=allprob,direct=direct,U=U,
      **dict(zip(['n00','n01','n10','n11'],mat.ravel()))))
  levels.append(raw)
 factors=np.array(levels)
 weights=(supports+1.)/(n+2.)
 norm=np.sum(factors*weights[:,None],axis=0)
 factors/=np.where(factors[0]==factors[1],factors[0],norm)
 assert (factors>0).all() and np.max(np.abs(np.sum(factors*weights[:,None],axis=0)-1.))<1.e-13
 if not ready:factors[:]=1.
 return stats,info,factors
def issue(xp,K,sig,model):
 x=feature(K,sig)
 ok=(x[:,0]>=0)&model[0]['ready']
 f=np.tile(xp[:,None],(1,5))
 f[ok,:4]*=model[-1][x[ok,0]]
 f[ok,4]*=model[-1][x[ok,1],0]
 return f,ok
