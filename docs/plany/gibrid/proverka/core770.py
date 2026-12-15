from core769 import *
from math import fsum
rules="B XP T P OR L_U L_P L_F L_M H_U H_P H_F H_M H_W R_U R_P R_F R_M".split()
def contributions(s,v,m,y,F,x):
 assert (np.isfinite(F)&(F>0)).all()
 for t,i in zip(*np.where(m&x[:,:,0].astype(bool))):
  donor=(v[t]==v[t,i])&m[t];donor[i]=False
  if donor.sum()<9:continue
  assert s[t]<v[t,i]<=s[-1]
  r=y[t,i]/F[t,i]
  q=fsum(y[t,donor]/F[t,donor])/int(donor.sum())
  assert r>0 and q>0 and np.isfinite(r+q)
  yield i,(v[t,i],x[t,i],r,q)
def weights(current,history):
 delta=history[:,1:13]-current[1:13]
 u=(delta*delta).sum(1)
 d=history[:,13];a=current[13]
 values=np.array([np.zeros_like(u),u,u+12*(d-a)**2,u+12*(d+a)**2])
 w=1/(1+values/24000000)
 w/=w.sum(axis=1,keepdims=True)
 return w
def transfer(current,old):
 v,z,r,q=zip(*old)
 w=weights(current,np.asarray(z))
 A=(w*r).sum(1);B=(w*q).sum(1)
 lam=1/(1+22*(w**2).sum(1))
 H0=lam*A+(1-lam)*B
 return A,np.r_[H0,lam[2]*A[1]+(1-lam[2])*B[1]],A-B
def redistribute(F,e,act):
 a=np.ones_like(e);limited=np.zeros((len(F),4),bool)
 for t in range(len(F)):
  ok=act[t]
  if ok.sum()<=1:continue
  w=F[t,ok]
  d=e[t,ok]-(e[t,ok]*w[:,None]).sum(0)/w.sum()
  deno=np.maximum(1,2*np.abs(d).max(0))
  limited[t]=deno>1
  a[t,ok]=1+d/deno
 assert (a>=0.5).all() and (a<=1.5).all()
 np.testing.assert_allclose((a*F[:,:,None]).sum(1),np.broadcast_to(F.sum(1)[:,None],(len(F),4)),rtol=1.e-11,atol=0.)
 return a,limited
def predict(history,cut,x,F):
 assert np.isfinite(F).all() and (F>0).all()
 act=x[:,:,0]>0
 L=np.ones((*act.shape,4));H0=np.ones((*act.shape,5));E=np.zeros_like(L)
 for i,arch in enumerate(history):
  assert all(t[0]<cut for t in arch)
  if len(arch)<2:act[:,i]=False;continue
  for t in np.flatnonzero(act[:,i]):L[t,i],H0[t,i],E[t,i]=transfer(x[t,i],arch)
 R,limited=redistribute(F,E,act)
 out=F[:,:,None]*np.concatenate((L,H0,R),axis=-1)
 assert (out>0).all() and np.isfinite(out).all()
 return out,act,limited
