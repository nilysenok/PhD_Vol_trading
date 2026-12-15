"""K629, sequential twice reorthogonalized cross-sectional directions."""
from core624 import *
RULES='B XP T P OR'.split()+[s+l for s in 'LJC' for l in 'RCEK']
def remove(x,basis):
 y=x.copy()
 for _ in range(2):
  for q in basis:
   y-=q[:,None]*np.einsum('i,ij->j',q,y)
 return y
def orth(V):
 basis=[]
 for u in V.T:
  y=remove(u[:,None],basis)[:,0]
  size=np.linalg.norm(y)
  if size>1e-10*max(1.,np.linalg.norm(u)):basis.append(y/size)
 return basis
def project(V,Z):
 basis=orth(V)
 dif=Z-Z.mean(0)
 size=np.linalg.norm(dif,axis=0)
 a=np.divide(dif,size,out=np.zeros_like(dif),where=size>1e-12)
 x=remove(a,basis)
 Q=np.stack(basis,axis=1)
 err=np.max(abs(np.einsum('ij,ik->jk',Q,x)))
 assert err<1.e-13 and np.max(np.abs(np.einsum('ij,ik->jk',Q,Q)-np.eye(len(basis))))<1.e-13
 return len(basis),a,x,size<=1e-12
def model(path,A,days=None,key=None,energy=None):
 b=np.log(path[:,:,2]/path[:,:,1])
 X=np.zeros((len(path),17,13));X[:,:,0]=A[:,:,0]
 for i,row in enumerate(A):
  rk=0;zero=np.ones(12,bool)
  if row[0,0]:
   V=np.column_stack([np.ones(17),b[i],row[:,1:3],row[:,5]])
   rk,a,x,k=project(V,row[:,6:])
   X[i,:,1:]=np.column_stack([np.column_stack((x[:,j:j+3],a[:,j])) for j in (0,3,6)])
   zero=k[[0,1,2,0,3,4,5,3,6,7,8,6]]
  share=np.sum(X[i,:,1:]**2,axis=0)
  assert np.max(share)<=1.+1.e-13 and np.all(share[zero]==0)
  if energy is not None:
   for j,r in enumerate(RULES[5:]):
    energy.append(dict(**key,s=str(days[i]),rule=r,rank=rk,zero=int(zero[j]),energy=share[j]))
 return X
def root(x,w,y,active=True):
 if not active:return 0.,0.
 def derivative(b):return np.sum(w*x*(y-1/(1+x*b)))+22*b
 lo,hi=-.5,.5
 if derivative(lo)>=0.:b=lo
 elif derivative(hi)<=0.:b=hi
 else:
  for _ in range(60):
   b=(lo+hi)*.5
   g=derivative(b)
   if g==0.:break
   if g>0:hi=b
   else:lo=b
  else:b=(lo+hi)*.5
 v=22*b+fsum(w*x*(y-1/(1+x*b)))
 err=abs(min(0.,v) if b==-.5 else max(0.,v) if b==.5 else v)
 assert np.isfinite(v) and err<=1.e-9
 return b,err
def stability(v,contrib):
 if not len(v):return 0.,0.,0.,False
 _,ix=np.unique(v,return_inverse=True)
 cv=np.bincount(ix,weights=contrib)
 total=fsum(cv)
 least,most=cv.min(),cv.max()
 flag=(min(total,fsum(np.delete(cv,np.argmax(cv))))>1.e-10 or max(total,fsum(np.delete(cv,np.argmin(cv))))<-1.e-10)
 return total,least,most,bool(flag)
def solve(mem,c,key,params):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,13))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all() and np.isfinite(x).all()
 ok=x[:,0]>0
 s,v,x,r=s[ok],v[ok],x[ok,1:],r[ok]
 days,ix,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[ix];beta=[]
 for col,rule in zip(x.T,RULES[5:]):
  b,e=root(col,w,r,len(days)>=22)
  total,low,high,stable=stability(v,w*col*(1-r))
  params.append(dict(**key,rule=rule,active_days=len(days),last=str(v.max()) if len(r) else '',beta=b,gradient=e,total=total,low=low,high=high,stable=stable))
  beta.append(b)
 return np.array(beta)
def predict(path,X,beta):
 den=1.+X[:,:,1:]*beta
 assert den.min()>=.5-1.e-14 and den.max()<=1.5+1.e-14
 F=np.concatenate([path,path[:,:,[1]]/den],axis=-1)
 assert F.shape[-1]==17 and np.isfinite(F).all() and (F>0).all()
 return F
