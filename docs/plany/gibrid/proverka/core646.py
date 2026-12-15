"""K649. Directed dyads, donor and receiver effects, transposed time."""
from core645 import *
def maps(R):
 q=np.nan_to_num(R,nan=0.)
 l=np.sqrt(np.sum(q*q,axis=2,keepdims=True))
 z=q*np.sqrt(51)/np.where(l>0,l,1.)
 ok=np.isfinite(R[:,:,:50].reshape(len(R),17,25,2)).all(-1).astype(float)
 def cross(a,b):
  out=np.einsum('tij,tkj->ik',a,b)
  np.fill_diagonal(out,0.)
  return out
 N=cross(ok,ok)
 x=ok*z[:,:,:50:2];y=ok*z[:,:,1:50:2]
 X=ok*np.sign(q[:,:,:50:2]);Y=ok*np.sign(q[:,:,1:50:2])
 W=np.stack([cross(X,Y),cross(abs(x),abs(y)),cross(np.minimum(x,0),-np.maximum(y,0)),cross(abs(X),abs(Y))])/(N+25)
 return W,N
def split_graph(W):
 WT=W.swapaxes(-1,-2)
 E=residual((W+WT)/2)
 K=(W-WT)/2
 p=K.mean(-1)
 F=K-(p[...,None]-p[...,None,:])
 for d in [-1,-2]:assert np.max(abs((E+F).sum(d)))<=1e-10
 return E,F
def project(W):
 d=W.shape[-1]
 assert W.shape[-3]==4 and d>=8
 E,F=split_graph(W);R=E+F
 U=np.repeat(R[...,3:,:,:],3,axis=-3)
 E,F,R=E[...,:3,:,:],F[...,:3,:,:],R[...,:3,:,:]
 C=np.concatenate([W[...,:2,:,:],R[...,2:,:,:]],axis=-3)
 allmaps=np.stack([R,E+np.roll(F,(-1,-1),axis=(-2,-1)),E,E-F,U,C],axis=-3)
 norm=np.sqrt((allmaps**2).sum((-2,-1)))
 assert (abs(norm[...,1]-norm[...,0])<1e-10).all() and (norm[...,2]<=norm[...,0]+1e-12).all()
 norm[...,1:4]=norm[...,0,None]
 ok=norm>1.e-12
 return np.where(ok[...,None,None],allmaps,0.),np.where(ok,norm,0.)
def forms(G,p):
 x,y=p[:,0],p[:,1]
 a=np.stack([x,abs(x),np.maximum(-x,0)],axis=1)
 b=np.stack([y,abs(y),np.maximum(y,0)],axis=1)
 ans=np.einsum('tca,tcmab,tcb->tcm',a,G,b)
 ans[:,2,5]=np.einsum('ta,tab,tb->t',np.maximum(-y,0),G[:,2,5],np.maximum(x,0))
 return ans
def cosine(mem,j,k):
 xs=pool([a[j] for a in mem])
 z=np.concatenate([v[:,[0,k]]-np.mean(v[:,[0,k]],axis=0) for _,_,v,_ in xs if len(v)] or [np.zeros((1,2))])
 norm=np.sqrt((z*z).sum(0))
 return abs(fsum(z[:,0]*z[:,1]))/(norm[0]*norm[1]) if min(norm)>1.e-12 else 1.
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
   den=0.5*norm[r]*(p*p).sum((1,2))[:,None,None]
   np.add.at(denom,(d,i),den)
   np.add.at(numerator,(d,i),forms(G[r],p))
 values=np.divide(numerator,denom,out=np.zeros_like(denom),where=denom>0)
 assert np.isfinite(denom).all() and (abs(values)<=1+1e-10).all()
 assert (abs(values[:,:, :,0]+values[:,:,:,3]-2*values[:,:,:,2])<1.e-10).all()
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
