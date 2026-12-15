"""K652. Pair products at a fixed realization under both directed clock masks."""
from core645 import *
from core646 import cosine
def transforms(obs):
 raw=np.where(np.isfinite(obs),obs,0.)
 scale=np.sqrt(np.sum(raw*raw,axis=2,keepdims=True))
 z=np.sqrt(51)*raw/np.where(scale>0,scale,1.)
 return np.stack([np.sign(raw),z*z,np.maximum(-z,0)],axis=3)
def maps(obs):
 f=transforms(obs)
 ok=np.isfinite(obs).astype(float)
 N=np.einsum('tij,tkj->ik',ok,ok);np.fill_diagonal(N,0.)
 B=np.einsum('tijc,tkjc->cik',f,f)/(N+51)
 B[:,np.arange(17),np.arange(17)]=0
 return B,N
def signals(W,R,prior):
 obs=R[:,:,:50].reshape(len(R),17,25,2)
 ok=np.isfinite(obs).all(3)
 codes=2**np.arange(17)
 bits=ok*codes[None,:,None]
 n=ok.sum(1)
 J=np.where(n>=9,bits.sum(1),0)
 buf=np.zeros((len(R),25,17,23))
 d,k=np.where(J)
 sub,idx=np.unique(J[d,k],return_inverse=True)
 members=(sub[:,None]&codes)>0
 T=transforms(R)
 mask=np.isfinite(prior)&(prior!=0)
 for size in np.unique(members.sum(1)):
  rows=np.where(members.sum(1)==size)[0]
  ids=np.where(members[rows])[1].reshape(len(rows),size)
  donors=np.where(~np.eye(size,dtype=bool))[1].reshape(size,size-1)
  order=ids[:,donors]
  L=np.roll(order,-1,axis=2)
  w=W[:,ids[:,:,None],order].transpose(1,2,3,0)
  alt=W[:,ids[:,:,None],L].transpose(1,2,3,0)
  at=np.where(np.isin(idx,rows))[0]
  for pos in range(0,len(at),192):
   s=at[pos:pos+192];r=rows.searchsorted(idx[s])
   t=d[s];u=k[s];i=ids[r]
   def get(slot):
    z=T[t[:,None],i,slot[:,None]]
    return z-z.mean(1,keepdims=True),mask[t[:,None],i,slot[:,None]]
   x,l=get(2*u);y,h=get(2*u+1)
   P=y[:,:,None]*x[:,donors];Q=x[:,:,None]*y[:,donors]
   a=(h[:,:,None]&l[:,donors]).astype(float);b=(l[:,:,None]&h[:,donors]).astype(float)
   target=np.ones((*i.shape,23))
   target[:,:,1]=size-1;target[:,:,2]=a.sum(2);target[:,:,3]=b.sum(2);target[:,:,4]=(a*b).sum(2)
   a=a[...,None];b=b[...,None]
   def reduce(q):return np.einsum('tijc,tijc->tic',w[r],q)
   wedge=P-Q
   left=reduce(a*P-b*Q);right=reduce(b*P-a*Q)
   np.testing.assert_allclose(left-right,reduce((a-b)*(P+Q)),atol=1.e-10)
   f=np.stack([reduce(wedge),np.einsum('tijc,tijc->tic',alt[r],wedge),reduce(a*b*wedge),left,right,reduce(P+Q)],3)
   target[:,:,5:]=f.reshape(len(i),size,18)
   buf[t[:,None],u[:,None],i]=target
 out=buf.sum(1)
 valid=out[:,:,1:2]>0
 out[:,:,5:]/=np.maximum(out[:,:,1:2],1.)
 assert np.isfinite(out).all()
 return np.concatenate([out,valid],axis=2)
def query(days,dates,obs):
 d=dates.searchsorted(days)-1
 c=dates.searchsorted(days[0]);W,N=maps(obs[:c].copy())
 out=np.zeros((len(days),17,24))
 valid=d>=1
 out[valid]=signals(W,obs[d[valid]],obs[d[valid]-1])
 stamps=np.full((len(days),2),np.datetime64('NaT','D'))
 stamps[valid]=dates[d[valid,None]-np.arange(2)]
 assert (stamps[valid,0]<days[valid]).all()
 return out,stamps,W,N
def check(days,dates,obs):
 a=query(days,dates,obs)
 for n in [1,len(days)]:
  cut=dates<days[n-1]
  b=query(days[:n],dates[cut],obs[cut])
  for x,y in zip((a[0][:n],a[1][:n],*a[2:]),b):np.testing.assert_array_equal(x,y)
 return a
def cols(j):return slice(5+j*6,11+j*6)
def ready(X,j):return X[:,:,23]>0
def gu(mem,j):
 seq=pool([x[j] for x in mem])
 z=[v[:,[3,4]] for _,_,v,_ in seq if len(v)]
 diff=any((abs(q[:,0]-q[:,1])>1.e-12).any() for q in z)
 y=np.concatenate([q-q.mean(0) for q in z] or [np.zeros((1,2))])
 norm=np.sqrt((y*y).sum(0))
 return diff,abs(fsum(y[:,0]*y[:,1]))/np.prod(norm) if min(norm)>1.e-12 else 1.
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
    Z=(X[:,:,5+j*6+k]-q['mean'])/q['scale']
    b=np.where((q['spread']>1.e-12)&ready(X,j),Z*q['theta'],0.)
   clips[rule]=(abs(b)>.5).sum(0)
   b=np.clip(b,-.5,.5)
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+b)
 assert np.isfinite(F).all() and (F>0).all()
 return F,clips
