"""K648. Direct Gram tables and ragged complete subgraphs."""
from core642 import *
from core643 import prepare,optimize
RULES='B XP T P OR'.split()+[s+l for s in 'SVA' for l in 'RLEGUC']
def maps(R):
 m=np.isfinite(R)
 q=np.where(m,R,0.)
 scale=np.sqrt((q*q).sum(2,keepdims=True))
 z=np.sqrt(51)*q/np.where(scale>0,scale,1.)
 def cross(q):
  out=np.einsum('tij,tkj->ik',q,q)
  np.fill_diagonal(out,0.)
  return out
 N=cross(m.astype(float))
 W=np.stack([cross(np.sign(q)),cross(abs(z)),cross(np.minimum(z,0))-cross(np.maximum(z,0))])/(N+51)
 return np.concatenate([W,(N/(max(1,len(q))*51))[None,:,:]]),N
def residual(W):
 n=W.shape[-1]
 s=W.sum(-1)
 main=(s-s.sum(-1,keepdims=True)/(2*(n-1)))/(n-2)
 R=W-main[...,None,:]-main[...,None]
 idx=np.arange(n)
 R[...,idx,idx]=0
 assert np.max(abs(R.sum(-1)))<=1.e-10
 return R
def project(W):
 d=W.shape[-1]
 assert W.shape[-3]==4 and d>=8
 P=residual(W)
 base=W[...,:3,:,:];pure=P[...,:3,:,:]
 beta=base.sum(-1)/(d-1)
 one=beta[...,None,:]*beta[...,None]
 ids=np.arange(d);one[...,ids,ids]=0
 allmaps=np.stack([pure,np.roll(pure,(-1,-1),axis=(-2,-1)),base-pure,base,np.repeat(P[...,3:,:,:],3,axis=-3),residual(one)],axis=-3)
 norm=np.sqrt((allmaps**2).sum((-2,-1)))
 ok=norm>1.e-12
 return np.where(ok[...,None,None],allmaps,0.),np.where(ok,norm,0.)
def forms(G,p):
 # p row contains two intervals on the very same set
 q=np.stack([p,abs(p),np.minimum(p,0)],axis=1)
 ans=np.einsum('tcab,tcmab->tcm',np.einsum('tcsa,tcsb->tcab',q,q),G)
 z=np.maximum(p,0)
 ans[:,2]-=np.einsum('tab,tmab->tm',np.einsum('tsa,tsb->tab',z,z),G[:,2])
 return ans
def signals(W,R):
 obs=R[:,:,:50].reshape(len(R),17,25,2)
 ok=np.isfinite(obs).all(3)
 codes=2**np.arange(17)
 bits=ok*codes[None,:,None]
 n=ok.sum(1,keepdims=True)-ok
 J=np.where(n>=8,bits.sum(1,keepdims=True)-bits,0)
 X=np.zeros((len(R),17,62));X[:,:,:25]=J;X[:,:,25]=(J>0).sum(2)
 slot,name,k=np.where(J)
 sub,idx=np.unique(J[slot,name,k],return_inverse=True)
 members=(sub[:,None]&codes)>0
 numerator=np.zeros((len(R),17,3,6));denom=np.zeros_like(numerator)
 for size in np.unique(members.sum(1)):
  rows=np.where(members.sum(1)==size)[0]
  ids=np.where(members[rows])[1].reshape(len(rows),size)
  edges=W[:,ids[:,:,None],ids[:,None,:]].transpose(1,0,2,3)
  G,norm=project(edges)
  at=np.where(np.isin(idx,rows))[0]
  for pos in range(0,len(at),512):
   s=at[pos:pos+512];r=rows.searchsorted(idx[s])
   d,i,u=slot[s],name[s],k[s]
   assert not (ids[r]==i[:,None]).any()
   p=obs[d[:,None],ids[r],u[:,None]].transpose(0,2,1)
   den=norm[r]*(p*p).sum((1,2))[:,None,None]
   np.add.at(denom,(d,i),den)
   np.add.at(numerator,(d,i),forms(G[r],p))
 values=np.divide(numerator,denom,out=np.zeros_like(denom),where=denom>0)
 assert np.isfinite(denom).all() and (abs(values)<=1+1e-10).all()
 X[:,:,26:]=np.concatenate([values,denom>0],axis=3).reshape(len(R),17,36)
 return X
def query(days,dates,obs):
 d=dates.searchsorted(days)-1
 assert (d>=0).all() and (dates[d]<days).all()
 W,N=maps(obs[:d[0]+1].copy())
 return signals(W,obs[d]),dates[d],W,N
def check(days,dates,obs):
 a=query(days,dates,obs)
 for n in [1,len(days)]:
  cut=dates<days[n-1]
  b=query(days[:n],dates[cut],obs[cut])
  for x,y in zip((a[0][:n],a[1][:n],*a[2:]),b):np.testing.assert_array_equal(x,y)
 return a
def cols(j):
 return slice(26+12*j,32+12*j)
def ready(X,j):
 return X[:,:,32+12*j:38+12*j].all(2)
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
def regress(mem,c):
 params={}
 for j,t in enumerate('SVA'):
  for k,mode in enumerate('RLEGUC'):
   counts,ctr,spread,ds,ids,x,r,w,v=prepare(mem,j,k)
   assert (v<c).all() and (r>=0).all()
   info=dict(n=counts,mean=ctr,spread=spread,days=len(ds),scale=0.,theta=0.,err=0.)
   if len(ds)>=22:
    scale=np.sqrt(fsum(w*(x-ctr[ids])**2)/len(ds))
    Z=(x-ctr[ids])/scale
    assert abs(fsum(w*Z*Z)-len(ds))<=1.e-10
    slope,_,err=optimize(Z,w,r)
    assert err<=1.e-9 and np.max(np.abs(Z*slope))<=.5+1e-14
    info.update(scale=scale,theta=slope,err=err)
   params[t+mode]=info
 return params
def forecasts(path,X,fit):
 F=np.empty((*X.shape[:2],23));F[:,:,:5]=path
 clips={}
 for j,t in enumerate('SVA'):
  for k,mode in enumerate('RLEGUC'):
   rule=t+mode;b=np.zeros_like(path[:,:,1])
   q=fit[rule]
   if q['days']>=22:
    Z=(X[:,:,26+j*12+k]-q['mean'])/q['scale']
    b=np.where((q['spread']>1.e-12)&ready(X,j),Z*q['theta'],0.)
   clips[rule]=(abs(b)>.5).sum(0)
   b=np.clip(b,-.5,.5)
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+b)
 assert np.isfinite(F).all() and (F>0).all()
 return F,clips
