"""K692. Direct projection of day-specific normal equations."""
from core688 import *
import core688 as prior
RULES=prior.RULES[:5]+[a+b for a in 'SVA' for b in 'RLEGDC']+list('UKJ')
CODES=RULES[5:]
def projectors():
 eye=np.eye(51)
 S=np.kron(np.eye(17)-1/17,np.eye(3))
 V=np.kron(np.eye(17),np.eye(3)-1/3)
 A=np.einsum('ij,jk->ik',V,S)
 K=eye-1/51
 P=dict(S=S,V=V,A=A,K=K,J=A)
 eq(A,np.einsum('ij,jk->ik',S,V))
 for p,n in zip(P.values(),[48,34,32,50,32]):
  assert np.linalg.matrix_rank(p)==n
  eq(p,p.T);eq(p.sum(0),np.zeros(51));eq(np.einsum('ij,jk->ik',p,p),p)
 return P
PROJ=projectors()
def restrict(b,key):
 if key=='S':return b-b.mean(axis=1,keepdims=True)
 if key=='V':return b-b.mean(axis=2,keepdims=True)
 if key in ['A','J']:return restrict(restrict(b,'V'),'S')
 if key=='K':return b-b.mean(axis=(1,2),keepdims=True)
 raise ValueError(key)
def day(r,edges,proj):
 n=len(r)
 M=np.zeros((n,51,51))
 M[:,np.arange(51),np.arange(51)]=(1+r)/68
 q=(r-1)/34
 if edges is not None:
  w=(r[:,:,None]+r[:,None,:])*edges/68
  M-=w
  M[:,np.arange(51),np.arange(51)]+=w.sum(2)
  q+=(r-np.einsum('ab,tb->ta',edges,r))/34
 if not n:return M,q
 P=PROJ[proj]
 y=dgemm(alpha=1,a=M.reshape(-1,51),b=P).reshape(n,51,51)
 m=dgemm(alpha=1,a=y.transpose(0,2,1).reshape(-1,51),b=P).reshape(n,51,51).transpose(0,2,1)
 v=dgemm(alpha=1,a=q,b=P)
 def applied(x):
  return restrict(np.ascontiguousarray(x).reshape(-1,17,3),proj).reshape(x.shape)
 eq(v,applied(q))
 eq(m,applied(applied(M).transpose(0,2,1)).transpose(0,2,1))
 return m,v
def pullback(M,q,w):
 n=len(q)
 if not n:return np.zeros((204,204)),np.zeros(204)
 val=np.empty((51,4,51,4))
 for i in range(51):
  val[i]=dgemm(alpha=1,a=w[:,i,:],b=(w*M[:,i,:,None]).reshape(n,204),trans_a=True).reshape(4,51,4)
 return val.reshape(204,204),dot(q,w)
def projected(r,w):
 W=networks();R=r.reshape(-1,51);Z=w.reshape(-1,51,4)
 for key in 'SVAKJ':
  mat,q=day(R,W[key],key)
  A,d=pullback(mat,q,Z)
  if key in 'SVA':
   for op in 'RGD':yield key+op,A,d
   yield key+'L',*pullback(*day(R,None,key),Z)
  else:yield key,A,d
def fit(r,w):
 sol={code:normal(code,A,d) for code,A,d in projected(r,w)}
 for code,A,d in prior.systems(r,w):
  if code=='U':sol[code]=normal(code,A,d)
  if code in ['SR','VR','AR']:sol[code[0]+'E']=sol[code[0]+'C']=normal(code,A,d)
 assert set(CODES)==set(sol)
 return sol
def actions(w,beta):
 cap=np.log(2.)
 raw=np.einsum('tnhj,knhj->tnhk',w,beta)
 out=np.zeros_like(raw);flags=np.zeros_like(raw,dtype=bool)
 for k,code in enumerate(CODES):
  b=np.ascontiguousarray(raw[:,:,:,k])
  if code.endswith('C') or code=='U':
   out[:,:,:,k]=np.clip(b,-cap,cap)
   flags[:,:,:,k]=abs(b)>cap
  else:
   x=restrict(b,code[0])
   radius=np.maximum(cap,abs(x).max((1,2),keepdims=True))
   y=x*(cap/radius)
   for a in x,y:
    assert np.max(abs(a-restrict(a,code[0])))<=1.e-9
   out[:,:,:,k]=y;flags[:,:,:,k]=(radius>cap)
 assert np.isfinite(out).all() and abs(out).max()<=cap+1.e-14
 return out,flags
def issue(xp,t,beta):
 y,caps=actions(inputs(xp,t),beta)
 f=xp[:,:,:,None]*np.exp(y)
 assert np.isfinite(f).all() and (f>0).all()
 return f,caps
def compare_actions(sol,w):
 b=np.stack([sol[k][0] for k in CODES])
 v,_=actions(w,b)
 for ch in 'SVA':
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ'):
   j=CODES.index(code)
   yield dict(channel=ch,control=code,maximum=abs(v[:,:,:,i]-v[:,:,:,j]).max(),db=abs(b[i]-b[j]).max())
