"""K628, one directed transfer evaluated on local exposures."""
from core624 import *
import core624
RULES=core624.RULES[:7]+[c+t for c in 'LJC' for t in 'IORCMD']
def model(path,X):
 x=core624.model(path,X)
 return np.concatenate([x,np.broadcast_to(np.arange(17),x.shape[:2])[...,None]],axis=-1)
def transfer(S,H,W):
 assert np.all(H>=0) and np.isfinite(S).all() and np.isfinite(H).all()
 np.testing.assert_array_equal(np.diag(W),0.)
 np.testing.assert_allclose(W.sum(1),1.,rtol=0,atol=1.e-14)
 direct=S/(22+H)
 weights=W[np.arange(17)[:,None],DONORS]
 flipped=W.T/W.sum(axis=0)[:,None]
 donors=direct[DONORS]
 priors=np.stack([np.einsum('ij,ij->i',weights,donors),
                  np.einsum('ij,ij->i',weights,np.roll(donors,-1,axis=1)),
                  donors.mean(1),np.einsum('ij,j->i',flipped,direct)],axis=1)
 post=(S[:,None]+22*priors)/(22+H[:,None])
 return np.column_stack((direct,np.full(17,fsum(S)/(22+fsum(H))),post))
def solve(mem,c,key,params,scale,W,loads):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,17))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ok=x[:,0]>0
 s,v,x,r=s[ok],v[ok],x[ok],r[ok]
 t,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];active=len(t)>=22;beta={}
 mu=np.zeros(17);sd=np.zeros(17)
 if len(s):
  for i,q in enumerate(x.T):
   mu[i]=q[0] if np.ptp(q)==0 else fsum(q*w)/len(t)
   sd[i]=np.sqrt(fsum(w*(q-mu[i])**2)/len(t))
 z=normed(x,mu,sd)
 for rule in RULES[5:7]:
  k=cols(rule)
  X=np.column_stack([np.ones(len(r)),z[:,k]])
  b,rank,grad=optimize(X,r,w,active)
  if active:
   res=w*(1-r*np.exp(-np.einsum('ij,j->i',X,b)))
   assert np.linalg.norm([22*q+fsum(a*res) for q,a in zip(b,X.T)])<1.e-9
  params.append(dict(**key,rule=rule,active_days=len(t),last=str(v.max()) if len(r) else '',gradient=grad,**{'b'+str(i):b[i] if i<len(b) else 0. for i in range(8)}))
  for col,i in enumerate(k,1):scale.append(dict(**key,rule=rule,col=col,mu=mu[i],sd=sd[i]))
  beta[rule]=b
 ids=x[:,16].astype(int)
 for col,w0,lab in zip([2,3,1],W,'LJC'):
  S=np.zeros(17);info=np.zeros(17)
  for i in range(17):
   sel=ids==i;v0=z[sel,col]
   S[i]=fsum(v0*(r[sel]-1));info[i]=fsum(v0*v0*r[sel])
  coeff=transfer(S,info,w0) if active else np.zeros((17,6))
  for i,nm in enumerate(NAMES):
   loads.append(dict(**key,ticker=nm,signal=lab,score=S[i],info=info[i],mu=mu[col],sd=sd[col],**dict(zip('IORCMD',coeff[i]))))
  beta[lab]=coeff
 return mu,sd,beta
def predict(path,X,fit):
 mu,sd,beta=fit
 z=normed(X,mu,sd)
 out=[path]
 for rule in RULES[5:7]:
  b=beta[rule]
  lp=b[0]+np.einsum('tij,j->ti',np.ascontiguousarray(z[:,:,cols(rule)]),b[1:])
  out.append((path[:,:,1]*np.exp(X[:,:,0]*lp))[:,:,None])
 for lab,col in zip('LJC',[2,3,1]):
  out.append(path[:,:,[1]]*np.exp((X[:,:,0]*z[:,:,col])[:,:,None]*beta[lab]))
 F=np.concatenate(out,axis=-1)
 assert F.shape[-1]==25 and np.isfinite(F).all() and (F>0).all()
 return F
