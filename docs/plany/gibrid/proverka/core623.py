"""K626. Grouped local stress on the confirmed K625 first-stage fit."""
from core622 import *
import core622
RULES=core622.RULES[:8]+['U']+[s+l for s in 'TJE' for l in 'RCLK']
def center(A):return A-A.mean(axis=-2,keepdims=True)
def matrix(parts):
 val=parts.sum(0)
 return center(val[0]/(22+val[1]))
def hull(candidates):
 low=np.min(candidates,axis=0);high=np.max(candidates,axis=0)
 return center(np.clip(np.zeros_like(low),low,high))
def ids(m,local):
 return np.arange(m)//5 if local else np.arange(m)%((m+4)//5)
def deletion(parts,local):
 idx=ids(len(parts),local)
 return hull([matrix(parts)]+[matrix(parts[idx!=a]) for a in np.unique(idx)])
def fit_extra(mem,beta,dfx,ufx):
 mu,sd,c=beta
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,9))
 ok=x[:,1]>0;s=s[ok];x=x[ok];i=x[:,8].astype(int)
 z=regressors(x,mu,sd)
 y=r[ok]*np.exp(-c['F'][i]-np.einsum('ij,j->i',np.column_stack([np.ones(len(s)),z[:,:4]]),c['G']))
 days,j,n=np.unique(s,return_inverse=True,return_counts=True)
 dates,X=fix(days,dfx,ufx)
 assert not np.isnat(dates).any()
 np.testing.assert_array_equal(x[:,1:8],X[j,0])
 unique,u=np.unique(dates,return_inverse=True)
 m=len(unique);p=np.max(np.abs(z[:,1:4]),axis=0,initial=0.)
 coefficients={r:np.zeros((17,3)) for r in ('U','TR','TK','JR','JK')}
 if m>=2 and len(days)>=22:
  group=np.zeros((m,2,17,3))
  for k,key in enumerate('VDR'):
   q=scorepart(y,key)
   e=q-np.bincount(j,weights=q)[j]/n[j]
   col=z[:,1+k]
   np.add.at(group[:,0,:,k],(u[j],i),col*e)
   np.add.at(group[:,1,:,k],(u[j],i),col**2*y)
  coefficients={'U':matrix(group),'TR':matrix(group[m//2:]),'TK':matrix(group[:m//2]),'JR':deletion(group,True),'JK':deletion(group,False)}
  np.testing.assert_allclose(coefficients['U'],np.stack([c[a+'R'] for a in 'VDR'],axis=1),rtol=1.e-10,atol=1.e-13)
 return m,p,coefficients
def exposure(z,p,radial=False):
 if not radial:return np.clip(z,-p,p)
 k=np.divide(abs(z),p,out=np.zeros_like(z),where=p>0)
 return z/np.maximum(k.max(-1,keepdims=True),1.)
def predict(path,x,beta,add):
 base=core622.calibrated(path,x,beta)[:,:,:8]
 m,p,C=add
 z=regressors(x,*beta[:2])[:,:,1:]*x[:,:,[1]]
 outside=int((np.abs(z[:,0,:3])>p).any(1).sum())
 f=[]
 for rule in RULES[8:]:
  a=C['U' if rule[0] in ('U','E') else rule[0]+('K' if rule[1]=='K' else 'R')]
  if rule.endswith('C'):a=np.roll(a,-1,axis=0)
  t=z[:,:,3:] if rule.endswith('L') else z[:,:,:3]
  if rule[0]=='E':t=exposure(t,p,rule=='EK')
  b=np.einsum('tnk,nk->tn',t,a)/3.
  f.append(base[:,:,7]*np.exp(b))
 F=np.concatenate([base,np.stack(f,axis=2)],axis=2)
 assert F.shape[-1]==21 and (F>0).all() and np.isfinite(F).all()
 np.testing.assert_allclose(np.log(F[:,:,8:]/F[:,:,[7]]).mean(1),0.,atol=1.e-13)
 return F,outside
