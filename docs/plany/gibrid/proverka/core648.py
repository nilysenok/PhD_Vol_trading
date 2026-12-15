"""K651. Common matured endpoints, minors and matched replacement profiles."""
from core645 import *
from core646 import cosine
from core592 import axis,BAD
II,JJ=np.where(~np.eye(17,dtype=bool))
I,J=np.triu_indices(17,1)
others=lambda i,j: [a for a in range(17) if a!=i and a!=j]
NK=np.array([others(i,j) for i,j in zip(II,JJ)])
kl=np.where(~np.eye(15,dtype=bool))
K0,L0=NK[:,kl[0]],NK[:,kl[1]]
DONS=np.array([others(i,j) for i,j in zip(I,J)])
def measures(axes,dates):
 Z=np.full((len(dates),17),np.nan)
 for i,(ds,y0) in enumerate(axes):
  idx=np.flatnonzero(y0>=0)
  if len(idx)<=22:continue
  y=y0[idx]
  baseline=np.array([fsum(y[k-22:k])/22 for k in range(22,len(y))])
  q=baseline>0
  Z[dates.searchsorted(ds[idx[22:][q]]),i]=(y[22:][q]-baseline[q])/(y[22:][q]+baseline[q])
 return Z
def mature(ds,Z,axes,h,c):
 row=np.arange(len(ds));done=np.isfinite(Z).all(1)
 mask=(row>=2)&(ds<c)&np.roll(done,1)&np.roll(done,2)
 finish=np.full(Z.shape,-1,int)
 for i,(days,_) in enumerate(axes):
  s=days[days<c]
  start=ds.searchsorted(s[:-h]);end=ds.searchsorted(s[h:])
  valid=np.isfinite(Z[end,i])
  finish[start[valid],i]=end[valid]
 mask&=(finish>=0).all(1)
 aligned=(finish==finish[:,:1]).all(1)
 return row[mask&aligned],finish[mask&aligned,0],int(sum(mask&~aligned))
def links(z,past):
 n=len(z);dim=past.shape[-1]
 C=np.zeros((17,17,dim))
 if n:
  yc=z-z.mean(0)
  xc=past-past.mean(0)
  C=np.einsum('ti,tjk->ijk',yc,xc)/(n+22)
 C[np.arange(17),np.arange(17)]=0.
 return C
def contract(C):
 # No path uses a diagonal entry.
 dim=C.shape[-1]
 lam=(C[II,JJ]**2).sum()/len(II)
 if dim==1:
  w=C[:,:,0];ref=w[K0,L0]
  minor=w[II,JJ,None]*ref-w[II[:,None],L0]*w[K0,JJ[:,None]]
  H=(ref**2).mean(1)
  r=(ref*minor).mean(1)[:,None]
 else:
  y=C[NK,JJ[:,None]]
  H=(y*y).sum(-1).mean(1)
  cov=np.einsum('bkl,bkm->blm',y,y)/15
  r=H[:,None]*C[II,JJ]-np.einsum('bli,bi->bl',cov,C[II,JJ])
 den=np.where(lam+H>0,lam+H,1)[:,None]
 R=np.zeros_like(C);R[II,JJ]=r/den
 D=np.zeros_like(C);D[II,JJ]=C[II,JJ]*H[:,None]/den
 h=np.zeros((17,17));h[II,JJ]=H
 return R,D,h,lam
def matched(C,R,D):
 dim=C.shape[-1]
 def restrict(X,j):return X[j[:,None],DONS].reshape(len(I),-1)
 ones=np.broadcast_to(np.tile(np.eye(dim),(15,1)),(len(I),15*dim,dim))
 A=np.concatenate([ones,np.stack([restrict(v,j) for v in [C,D] for j in [I,J]],axis=2)],axis=2)
 norms=np.sqrt((A*A).sum(1,keepdims=True))
 basis,s,_=np.linalg.svd(A/np.where(norms==0,1,norms),full_matrices=False)
 keep=s>1e-10*s[:,:1]
 basis*=keep[:,None,:]
 both=np.stack([restrict(R,I),restrict(R,J)],axis=1)
 proj=np.einsum('bfc,bqc->bqf',basis,np.einsum('bfc,bqf->bqc',basis,both))
 diff=both-proj
 norm=lambda x:np.sqrt((x*x).sum(2))
 length=norm(diff)
 active=(length>1e-10*norm(both)).all(1)
 u=diff*active[:,None,None]
 swapped=u[:,::-1,:]*np.divide(length,length[:,::-1],out=np.zeros_like(length),where=length[:,::-1]>0)[:,:,None]
 np.testing.assert_allclose(norm(proj+u),norm(proj+swapped),atol=1.e-14)
 np.testing.assert_allclose(np.einsum('bfc,bqf->bqc',A,u-swapped),0,atol=1.e-12)
 combined=np.zeros((17,17,dim,3));availability=np.zeros(17,int)
 allterms=np.stack([proj+u,proj+swapped,proj],axis=3)
 for l,idx in enumerate([I,J]):
  np.add.at(combined,(idx[:,None],DONS),allterms[:,l].reshape(len(I),15,dim,3)/240.)
  np.add.at(availability,idx,active.astype(int))
 return combined,availability,keep.sum(1)
def transform(C,x):
 R,D,H0,lam=contract(C)
 M,active,rank=matched(C,R,D)
 own=x[:,:,0] if x.shape[-1]==1 else x[:,:,0]-x[:,:,1]
 raw=np.einsum('ijk,tjk->ti',C,x)/16.
 out=np.concatenate([np.einsum('ijkr,tjk->tir',M,x),raw[:,:,None],own[:,:,None],((own.sum(1,keepdims=True)-own)/16)[:,:,None]],axis=2)
 return out,(C,R,D,H0,lam,M,active,rank)
def query(days,axes,h):
 dates=np.unique(np.concatenate([t for t,y in axes]))
 Z=measures(axes,dates)
 c=days[0]
 s,v,nother=mature(dates,Z,axes,h,c);n=len(s)
 assert (dates[v]<c).all()
 loc=dates.searchsorted(days)
 assert (loc>=2).all()
 prev=np.stack([Z[loc-1],Z[loc-2]],axis=2)
 valid=np.isfinite(prev).all((1,2))&(n>=22)
 X=np.zeros((len(days),17,19))
 X[:,:,18]=valid[:,None]
 diagnostics=[]
 for j in range(3):
  history=np.stack([Z[s-1],Z[s-2]],axis=2)
  y=Z[v]
  x=prev[valid]
  if j!=2:x=x[:,:,:1];history=history[:,:,:1]
  if j==1:
   x=np.maximum(x,0)**2;history=np.maximum(history,0)**2;y=np.maximum(y,0)**2
  C=links(y,history)
  X[valid,:,cols(j)],g=transform(C,x)
  diagnostics.append(g)
 assert np.isfinite(X).all()
 jp=Z[v]>0;positive=jp.sum(0)
 overlap=np.einsum('ti,tj->ij',jp.astype(int),(Z[s-1]>0).astype(int))
 return X,dates[loc-1],dates[loc-2],diagnostics,(dates[s],dates[v],nother,positive,overlap)
def check(days,axes,h):
 a=query(days,axes,h)
 for n in (1,len(days)):
  cut=[(d[d<days[n-1]].copy(),y[d<days[n-1]].copy()) for d,y in axes]
  b=query(days[:n],cut,h)
  for x,y in zip(a[:3],b[:3]):np.testing.assert_array_equal(x[:n],y)
  for l,r in zip(a[3],b[3]):
   for x,y in zip(l,r):np.testing.assert_array_equal(x,y)
  for x,y in zip(a[4],b[4]):np.testing.assert_array_equal(x,y)
 return a
def cols(j):return slice(j*6,(j+1)*6)
def ready(X,j):return X[:,:,18]>0
def pairs_for(axes,days,X,j,h,xp=None,positive=False):
 ok=ready(X,j);train=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  init=ids[:-h];end=ids[h:]
  s=ds[init];v=ds[end];u=days.searchsorted(s)
  assert (ds[init+h]==v).all() and (days[u]==s).all()
  use=ok[u,i]&((y[end]>0) if positive else (y[end]>=0))
  r=np.zeros(len(u)) if xp is None else y[end]/xp[u,i]
  train.append((s[use],v[use],X[u[use],i,cols(j)],r[use]))
 return train
def forecasts(path,X,fit):
 F=np.empty((*X.shape[:2],23));F[:,:,:5]=path
 clips={}
 for j,t in enumerate('SVA'):
  for k,mode in enumerate('RLEGUC'):
   rule=t+mode;b=np.zeros_like(path[:,:,1])
   q=fit[rule]
   if q['days']>=22:
    Z=(X[:,:,j*6+k]-q['mean'])/q['scale']
    b=np.where((q['spread']>1.e-12)&ready(X,j),Z*q['theta'],0.)
   clips[rule]=(abs(b)>.5).sum(0)
   b=np.clip(b,-.5,.5)
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+b)
 assert np.isfinite(F).all() and (F>0).all()
 return F,clips
