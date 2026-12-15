"""K685. Independent joint observations and ridge with an empirical centre."""
import pandas as pd
from core650 import *
import core681 as market681
from types import SimpleNamespace
def panel(raw):
 a=market681.prior(*market681.panel(raw))
 latest=np.vstack([np.zeros((1,17)),a.q])
 a.D=a.sums/22
 a.z=(latest-a.D)/np.where(a.D>0,latest+a.D,1.)
 a.ok=np.isfinite(a.X).all(-1)&(a.D>0)
 return a
def train(a,cut,h):
 v,M,_=market681.targets(a,h)
 records=[];valid=True
 for i in range(17):
  origin=np.flatnonzero((v[:,i]>=0)&(v[:,i]<cut)&np.isfinite(M[:,i])&a.ok[:-1,i])
  s=origin[a.q[v[origin,i],i]>0]
  end=v[s,i]
  assert (s<end).all() and (end<cut).all()
  m=M[s,i];y=a.q[end,i]/a.D[s,i]
  x=a.X[s,i];d=np.column_stack([m,np.maximum(m-1.,0.),a.z[s,i]])
  high=int((m>1).sum())
  valid=valid and len(s)>=22 and 0<high<len(s) and np.ptp(x,axis=0).min()>1e-12 and np.ptp(d[:,2])>1e-12
  records.append(SimpleNamespace(x=x,s=s,v=end,d=d,y=y,mu=d.mean(0) if len(d) else np.zeros(3),base=y.mean() if len(d) else 0.,high=high))
 return records,bool(valid)
def solve(H,b):
 A=H+22*np.eye(H.shape[-1])
 t=np.linalg.solve(A,b)
 err=abs(np.einsum('ij,j->i',A,t)-b)
 assert err.max()<=1.e-9*(1+abs(b).max()) and np.isfinite(t).all()
 return t
def ridge(data,J,common):
 H=[];b=[]
 for t in data:
  D=t.d[:,J]-t.mu[list(J)]
  H.append(np.einsum('ki,kj->ij',D,D))
  b.append(np.einsum('ki,k->i',D,t.y-t.base))
 pooled=solve(np.mean(H,axis=0),np.mean(b,axis=0))
 own=np.stack([solve(H0,b0+22*(pooled if common else 0.)) for H0,b0 in zip(H,b)])
 return pooled,own
def integrate(t,x):
 weights=np.ones((len(x),len(t.x)))+22/len(t.x)
 for k in range(3):weights-=abs(x[:,None,k]-t.x[None,:,k])/3
 assert (weights>0).all()
 expect=lambda v:(weights*v).sum(1)/weights.sum(1)
 mu=expect(t.d[:,0]);tau=expect(t.d[:,1])
 F=np.maximum((mu/t.mu[0])[:,None]*t.d[:,0]-1.,0.).mean(1)
 for z in [tau,F]:
  eps=1.e-12*(1+mu)
  assert (np.maximum(mu-1.,0.)<=z+eps).all() and (z<=mu+eps).all()
 return mu,tau,F
def features(a,cut,days,h):
 data,ok=train(a,cut,h)
 idx=a.d.searchsorted(days)
 assert idx[0]>=cut
 X=np.zeros((len(days),17,19));attr=[];cfg=[(0,1),(0,1),(0,1,2)]
 if ok:
  beta=[ridge(data,J,j>0) for j,J in enumerate(cfg)]
  linear=[ridge(data,tuple(k for k in J if k!=1),j>0)[1] for j,J in enumerate(cfg)]
 for i,t in enumerate(data):
  use=a.ok[idx,i]&ok
  X[use,i,18]=1.
  slopes=np.zeros(7)
  if ok:
   slopes=np.concatenate([b[i] for p,b in beta])
   mu,tau,F=integrate(t,a.X[idx[use],i])
   dev=np.column_stack([mu,tau,a.z[idx[use],i]])-t.mu
   def project(w,b):return np.sum(np.ascontiguousarray(w)*b[None,:],axis=1)/t.base
   for j,J in enumerate(cfg):
    pooled,B=beta[j];b=B[i];u=dev[:,J].copy()
    main=project(u,b)
    alt=dev[:,[k for k in J if k!=1]]
    delta=project(alt,linear[j][i])
    whole=project(u,pooled)
    wrong=project(u,B[(i+1)%17])
    u[:,1]=F-t.mu[1];fixed=project(u,b)
    assert (abs(main-fixed-b[1]*(tau-F)/t.base)<=1.e-9).all()
    base=X[use,i,6] if j==2 else mu/t.mu[0]-1
    X[use,i,6*j:6*j+6]=np.column_stack([main,wrong,delta,whole,fixed,base])
  attr.append(dict(ticker=NAMES[i],n=len(t.y),high=t.high,M=t.mu[0],W=t.mu[1],z=t.mu[2],Y=t.base,ready=int(sum(use)),**dict(zip('SM SW VM VW AM AW Az'.split(),slopes))))
 for j,k in ((3,9),(5,11),(17,6)):np.testing.assert_equal(X[:,:,j],X[:,:,k])
 assert np.isfinite(X).all()
 return X,attr,data,ok
def check(raw,a,days,h):
 cut=a.d.searchsorted(days[0]);X,g,b,ok=features(a,cut,days,h)
 for j in [0,len(days)-1]:
  sub=panel(raw[raw.date<pd.Timestamp(days[j])])
  assert len(sub.d)==a.d.searchsorted(days[j])
  Y,p,r,active=features(sub,cut,days[j:j+1],h)
  assert ok==active
  np.testing.assert_equal(X[j],Y[0])
  for v,w,i,l in zip(g,p,b,r):
   for k in v:
    if k!='ready':assert v[k]==w[k],(v,w,k)
   for k in ('s','v','x','d','y'):np.testing.assert_equal(getattr(i,k),getattr(l,k))
 return X,g,ok
