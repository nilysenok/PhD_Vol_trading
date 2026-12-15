"""K604 independent fixed-quarter repeatability estimates."""
from core596 import replay,base,NAMES,H,logf,forecast
from core597 import gains
from math import fsum
import numpy as np
RULES='B XP F T C R R0 D DM D0 H S S0 L'.split()
def signals(axes,c,dates):
 first,hist,v,*_=replay(axes,c)
 B=[];T=[];tp=[];X=[]
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(dates)
  b,t=zip(*(base(y[:a]) for a in idx))
  B.append(b);T.append(t)
  k=idx-first[i]
  state=hist[k.clip(min=0),:,i].T
  tp.append((k>=0)&((logf(state,v[i],1)-logf(state,v[i],23))>1.e-10))
  X.append([np.where(k>=0,forecast(state,v[i],h),b) for h in H])
 return np.asarray(tp).T,np.array(X).transpose(2,0,1),np.array(B).T,np.array(T).T

def joint(axes,dates,pack,h):
 tp,xp,B,t=pack
 starts=[];ends=[];r=[];level=[];sign=[]
 for i,(d,y) in enumerate(axes):
  select=(d>=dates[0])&(d<=dates[-1])
  days=d[select];obs=y[select];good=np.isfinite(obs[h:])
  starts.append(days[:-h][good]);ends.append(days[h:][good])
  a=dates.searchsorted(starts[-1])
  assert np.array_equal(dates[a],starts[-1])
  x=xp[a,i,H.index(h)]
  r.append(obs[h:][good]/x)
  level.append(x);sign.append(tp[a,i])
 common=np.array(sorted(set.intersection(*(set(a) for a in ends))),dtype='datetime64[D]')
 def align(arr):
  return np.stack([x[d.searchsorted(common)] for x,d in zip(arr,ends)],axis=1)
 return common,align(starts),align(r),align(level),align(sign)
def center(arr):return arr-arr.mean()
def agree(a,c):
 t=(a+c)*.5;u=(c-a)*.5
 ac=(a*c).mean();tt=(t*t).mean();uu=(u*u).mean()
 assert np.isclose(ac,tt-uu,atol=1.e-14)
 lam=np.clip(ac/tt,0.,1.) if tt>1.e-20 else 0.
 perp=u-t*((u*t).mean()/tt) if tt>1.e-20 else u
 return t,u,perp,dict(ac=ac,tt=tt,uu=uu,lam=lam)
def shift(eta,valid):
 new=eta.copy();new[valid]=np.roll(eta[valid],-1)
 return new
def contrast(p,b,z):
 return np.where((p>0)&(p<1),np.exp(b*z)/(1+p*np.expm1(b)),1.)
def quarter(r,t):
 u=(1.+r.sum(0))/(len(r)+1)
 n=np.stack([(~t).sum(0),t.sum(0)])
 s=np.stack([(r*~t).sum(0),(r*t).sum(0)])
 q=(s.sum(1)+17)/(n.sum(1)+17)
 local=(s+11*q[:,None])/(n+11)
 return u/u.mean()-1,n,q,local
def fit(parts):
 if len(parts)<2 or min(len(a[0]) for a in parts)<22:return None
 assert len(parts)==2 and parts[0][0][-1]<parts[1][0][0]
 k=[quarter(a[2],a[4]) for a in parts]
 a,c=[q[0] for q in k]
 t,u,perp,summary=agree(a,c)
 R=1.+summary['lam']*t
 d=perp/(1+abs(perp))
 eta=np.zeros_like(R)
 valid=np.logical_and.reduce([np.all(q[1]>0,axis=0) for q in k])
 b=[np.log(q[3][1]/q[3][0]) for q in k]
 state=dict(ac=0.,tt=0.,uu=0.,lam=0.)
 if valid.sum()>=2:
  w,_,_,state=agree(*[center(x[valid]) for x in b])
  eta[valid]=state['lam']*w
 theta=np.mean([np.log(q[2][1]/q[2][0]) for q in k]) if all(np.all(q[1].sum(1)>0) for q in k) else 0.
 _,_,r,xp,z=[np.concatenate(col) for col in zip(*parts)]
 g=(22+fsum(r.mean(1)))/(22+len(r))
 p=(xp*z).sum(0)/xp.sum(0)
 rotated=shift(eta,valid)
 info=dict(A=a,C=c,T=t,U=u,perp=perp,R=R,d=d,p=p,eligible=valid,eta=eta,shift=rotated)
 glob=dict(**summary,**{'s'+j:v for j,v in state.items()},g=g,theta=theta)
 for i,(_,n,q,local) in enumerate(k):
  for j in (0,1):
   info[f'n{i}{j}']=n[j];info[f'q{i}{j}']=local[j]
   glob[f'Q{i}{j}']=q[j]
 M=np.ones((2,17,12))
 M[:,:,1]=1+t;M[:,:,2]=1+c;M[:,:,3]=R;M[:,:,4]=np.roll(R,-1)
 for j,dd in enumerate((d,-d,np.roll(d,-1)),5):
  h=R*np.exp(dd);M[:,:,j]=h/h.mean()
 for j,beta in enumerate((theta,theta+eta,theta+rotated,eta),8):
  Hnew=contrast(p,beta,np.array([[0],[1]]))
  M[:,:,j]=R*Hnew
  np.testing.assert_allclose((xp*Hnew[z.astype(int),np.arange(17)]).sum(0),xp.sum(0),atol=1e-14,rtol=1e-12)
 assert np.isfinite(M).all() and (M>0).all()
 return g*M,info,glob
def issue(pack,model,h):
 z,X,B,t=pack
 xp=X[:,:,H.index(h)]
 values=np.ones((2,17,12)) if model is None else model[0]
 f=xp[:,:,None]*values[z.astype(int),np.arange(17)]
 return np.concatenate([B[:,:,None],xp[:,:,None],f],axis=-1)
