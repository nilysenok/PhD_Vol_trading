"""K595 independent Gaussian filter. Axes are own sessions, not calendar days."""
from math import exp,fsum,log
import numpy as np
from scipy.special import roots_hermitenorm, wrightomega
from scipy.optimize import nnls
NAMES=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
H=(1,5,22)
K=(1,5,22,44)
PHI=exp(-0.2)
DES=np.array([[k,2*(1-PHI**k),2] for k in K],float)
RULES=('S',)+tuple(a+b for a in 'LZX' for b in 'GIP')
R,W=roots_hermitenorm(21)
LW=np.log(W)+.5*R**2
BAD=np.datetime64('2015-01-20')
def axis(df):
 out=[]
 for nm in NAMES:
  g=df.loc[df.ticker==nm,['date','rv']].sort_values('date')
  d=g.date.to_numpy(dtype='datetime64[D]');y=g.rv.to_numpy(float)
  assert (np.diff(d)>np.timedelta64(0,'D')).all() and (np.isnan(y)|(np.isfinite(y)&(y>=0))).all()
  y=np.where((nm=='IRAO')&(d==BAD),np.nan,y)
  out.append((d,y))
 return out

def fit(y):
 x=np.zeros_like(y);good=y>0;x[good]=np.log(y[good])
 holes=np.cumsum(np.r_[0,~good]);mom=[]
 for k in K:
  valid=(holes[k+1:]==holes[:-k-1])
  d=(x[k:]-x[:-k])[valid];n=len(d)
  m=0;free=0
  for start in np.flatnonzero(valid):
   if start>=free:m+=1;free=start+k+1
  mom.append((n,m,np.var(d) if n else np.nan))
 ok=min(row[0] for row in mom)>=2
 theta=nnls(DES,np.array(mom)[:,2])[0] if ok else np.zeros(3)
 return ok,np.array(mom),theta

def pool(v):
 ok=np.array([a[0] for a in v]);raw=np.array([a[2] for a in v]);m=np.array([a[1][-1,1] for a in v])
 g=raw[ok].mean(0) if ok.any() else np.zeros(3)
 leave=np.array([raw[mask].mean(0) if mask.any() else g for mask in (ok&(np.arange(len(v))!=i) for i in range(len(v)))])
 lam=np.where(ok,m/(m+6),0.)[:,None]
 i=np.where(ok[:,None],raw,g)
 return np.stack((np.tile(g,(len(v),1)),i,lam*i+(1-lam)*leave),axis=1),lam.ravel()

def moments(a,V,y):
 assert (V>=0).all()
 b=a.copy();C=V.copy()
 use=(V>0)&(y>0);zero=y==0
 b[zero]-=V[zero]
 if use.any():
  A=a[use,None];S=V[use,None];Y=y[use,None]
  w=wrightomega(np.log(Y)+np.log(S)+S-A)
  u=A-S+w;D=S/(1+w)
  delta=np.sqrt(D)*R
  # Difference of log densities against the mass at the mode.
  logwt=LW-(w*np.expm1(-delta)+w*delta+.5*delta**2)/S
  p=np.exp(logwt-logwt.max(axis=1,keepdims=True))
  p/=p.sum(1,keepdims=True)
  shift=(p*delta).sum(1,keepdims=True)
  b[use]=(u+shift).ravel()
  C[use]=(p*(delta-shift)**2).sum(1)
 return b,C

def step(st,q,v,y):
 l,z,p,r,t=st
 l=l-.5*q;z=PHI*z;p=p+q;r=r*PHI;t=t*PHI**2+(1-PHI**2)*v
 a=l+z-.5*v;V=p+r+r+t
 assert np.min(V)>=-2e-12
 b,C=moments(a,np.maximum(V,0),y)
 k=np.where(V>0,(p+r)/np.where(V>0,V,1),0)
 j=np.where(V>0,(r+t)/np.where(V>0,V,1),0)
 diff=C-V
 st=np.array((l+k*(b-a),z+j*(b-a),p+k*k*diff,r+k*j*diff,t+j*j*diff))
 # Symmetry by construction. Check smaller eigenvalue at every step.
 assert np.isfinite(st).all() and np.min(st[2]+st[4]-np.hypot(st[2]-st[4],2*st[3]))>=-2e-12
 return st

def forecast(st,v,h):
 l,z,p,r,t=st;d=PHI**(h+1)
 return np.exp(l+z*d+.5*(p+2*r*d+(t-v)*d*d))

def base(y):
 vals=y[y>0]
 if len(vals)==0:raise ValueError('no past positive RV')
 if len(y)<22 or not (y[-22:]>0).all():return fsum(vals)/len(vals),-1
 a=list(map(int,np.rint(y[-22:]*1e12)))
 return fsum(y[-22:])/22,int(17*sum(a[-5:])>5*sum(a[:-5]))

def simulate(axes,c,dates):
 assert dates[0]>=c
 n=len(axes)
 ends=np.array([d.searchsorted(c) for d,y in axes])
 fits=[fit(y[:end]) for (d,y),end in zip(axes,ends)]
 params,lam=pool(fits)
 q=np.zeros((n,len(RULES)));v=q.copy()
 q[:,1:4]=q[:,7:]=params[:,:,0]
 v[:,4:7]=v[:,7:]=params[:,:,1]
 st=np.zeros((5,*q.shape));st[2]=1/22;st[4]=v
 cold=np.ones(n,bool)
 histories=[];indices=[];baselines=[]
 for i,((d,y),end) in enumerate(zip(axes,ends)):
  ix=np.flatnonzero(y[:end]>0)[:22]
  stops=d.searchsorted(dates)
  baselines.append([base(y[:stop]) for stop in stops])
  if len(ix)<22:
   histories.append([]);indices.append(np.zeros(len(dates),int));continue
  cold[i]=False;st[0,i]=log(fsum(y[ix])/22)-1/44
  start=ix[-1]+1
  histories.append(y[start:stops[-1]]);indices.append(stops-start)
 B,t=np.array(baselines).transpose(2,1,0)
 ns=max(map(len,histories))
 states=np.empty((ns+1,*st.shape));states[0]=st
 hist=np.full((ns,n),np.nan)
 for i,y in enumerate(histories):hist[:len(y),i]=y
 for j,obs in enumerate(hist):
  st=step(st,q,v,np.broadcast_to(obs[:,None],q.shape))
  states[j+1]=st
 # Gather only own past indices. No forecast accesses padded steps.
 inp=states[np.array(indices).T,:,np.arange(n),:].transpose(2,0,1,3)
 out={h:np.concatenate((B[...,None],np.where(cold[:,None],B[...,None],forecast(inp,v,h))),axis=2) for h in H}
 assert all(np.isfinite(a).all() and (a>0).all() for a in out.values())
 return out,t.astype(int),fits,params,lam,inp[:,[0,-1]],cold
