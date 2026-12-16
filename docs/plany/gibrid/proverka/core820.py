from core819 import *
from math import fsum
W=np.arange(-2,3,dtype=float)
P0=np.eye(5)-.2-np.outer(W,W)/10
channels='KGE'
def project(z,sign):
 p=dot(z,sign[:,None])
 c=z-z.mean(2,keepdims=True)
 A=np.einsum('ij,ik->ijk',p,p)-np.einsum('ijk,ilk->ijl',c,c)/240
 K=A.mean((1,2))
 G=np.einsum('ijk,j,k->i',A,W,W)/50
 E=np.einsum('ijk,k->i',A,W)/50
 C=np.trace(A,axis1=1,axis2=2)/5
 L=np.diagonal(A,offset=1,axis1=1,axis2=2).mean(1)
 np.testing.assert_allclose(C,K+G+np.einsum('jk,ijk->i',P0,A)/5,rtol=0,atol=2e-15)
 return np.column_stack([K,G,E]),C,L
def matrix25(s,axes):
 x,m=build(s,axes);f=np.zeros((*x.shape[:2],25));f[:,:,:19]=x
 for i in range(17):
  k=m[:,i,29]>=0
  if not k.any():continue
  t=m[k,i,:27].astype('datetime64[D]')
  y=np.stack([r[d.searchsorted(t)] for j,(d,r) in enumerate(axes) if i!=j],axis=2)
  assert (y>0).all() and (t[:,-1]<s[k]).all()
  b=y[:,:22].mean(1,keepdims=True)
  z=(y[:,22:]-b)/(y[:,22:]+b)
  for j in [0,1]:
   sign=2*((m[k,i,27+j,None]>>np.arange(16))&1)-1
   q,C,L=project(z,sign)
   np.testing.assert_allclose(C,x[k,i,13+j],rtol=0,atol=1.e-15)
   np.testing.assert_allclose(L,x[k,i,17+j],rtol=0,atol=1.e-15)
   f[k,i,19+j::2]=q
 return f,m
def orient(old,rho,f,ok):
 signs=np.zeros((3,3),int);distinct=np.zeros(3,int);x=np.zeros((len(f),3));clip=np.zeros(3,int)
 if len(old)<22:return distinct,signs,x,clip
 z,mu,s=normalize(old)
 q=(f-mu)/s
 for j,col in enumerate((19,21,23)):
  cols=list(range(19))+[col+1]
  L=z[:,cols];b=np.linalg.lstsq(L,z[:,col],rcond=1e-12)[0]
  r=z[:,col]-np.einsum('ij,j->i',L,b)
  den=np.max(abs(r))
  if den<=1e-10:continue
  distinct[j]=1
  d=np.mean((r/den)[:,None]*(rho-1),0)
  signs[:,j]=np.where(abs(d)>1e-12,np.sign(d),0)
  curr=np.where(ok,(q[:,col]-np.einsum('ij,j->i',q[:,cols],b))/den,0.)
  clip[j]=sum(abs(curr)>1+1e-12)
  x[:,j]=np.clip(curr,-1.,1.)
 return distinct,signs,x,clip
def terms(y1,yh,f1,fh,w1,wh):
 vals=np.stack([w1*(y1/f1-1),w1*(yh-y1)/f1,w1*yh*(1/fh-1/f1),(wh-w1)*(yh/fh-1)],axis=-1)
 np.testing.assert_allclose(vals.sum(-1),wh*(yh/fh-1),atol=1e-12,rtol=1.e-12)
 return vals
def daily(v,z):
 u,idx=np.unique(v,return_inverse=True)
 p=np.bincount(idx,weights=z)
 assert abs(fsum(p)-fsum(z))<1e-12
 return p.max(),p.min()
