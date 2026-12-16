from core808 import *
from core796 import fit,project,modes
from core592 import base
O=list(range(15))
sets=dict(O=O,A=O+[15],R=O+[15,16],S=O+[15,17],H=O+[18],M=O+[15,19],D=O+[15,20])
rules='B XP T P OR'.split()+[k+'_'+v for k in sets for v in modes]
def features(z,B):
 out=np.zeros((*B.shape,21))
 y=metrics(z)
 ok=(z[:,:,1]==3)&(y[:,:,12]==1)&(y[:,:,9]>0)
 rows,i=np.nonzero(z[:,:,1]==3)
 if not len(i):return out,ok
 n,t,_,A,_,R,_,S,D,Z,YS=y[rows,i,:11].T
 r=z[rows,i,5:];obs=r!=NA
 T=keys(r)[:,:,0]>z[rows,i,3,None]
 x=np.where(obs,r,0);N=x<0;P=(x>0).astype(int)
 Q=np.array([sum(v*v for v in q) for q in x.tolist()],float)
 p=x.astype(float)**2/Q[:,None]
 m=obs.sum(1);np.testing.assert_equal(m,z[rows,i,2])
 j=np.arange(50).reshape(5,10)[:,1:-1].ravel()
 e=obs[:,j]&obs[:,j-1]&obs[:,j+1]
 w=.5*(P[:,j+1]+P[:,j-1])
 u=P[:,j+1]-P[:,j-1]
 b=e*p[:,j]*N[:,j]
 F=(b*u).sum(1);bc=(b*w).sum(1)
 te=np.divide((e*p[:,j]*T[:,j]).sum(1),Z,out=np.zeros_like(Z),where=Z>0)
 M=(b*(T[:,j]-te[:,None])*w).sum(1)
 ids=np.full(B.shape,-1);ids[rows,i]=np.arange(len(i))
 same=(z[rows,:,0]==z[rows,i,0,None])&(ids[rows]>=0)&(i[:,None]!=np.arange(17))
 def shape(x):return x.reshape(-1,5,10)
 mask=shape(obs);k=ids[rows]
 use=same[:,None,:]&mask.all(2)[k].transpose(0,2,1)
 v=shape(p*N)
 c,_,avail=external(mask,shape(p),shape(N*(T-t[:,None])),k,use)
 cN=np.zeros_like(c)
 Gt=(v*c).sum((1,2))
 W=np.zeros(len(i));rot=np.zeros_like(mask)
 for f in range(5):
  h=use[:,f,:]
  total=np.einsum('ij,ijk->ik',h.astype(np.int64),shape(N)[:,f,:][k].astype(np.int64))
  denom=np.maximum(h.sum(1,keepdims=True),1)
  breadth=total/denom
  size=avail[:,f].sum(1,keepdims=True)
  nums=(total*size-(total*avail[:,f]).sum(1,keepdims=True))*avail[:,f]
  assert not nums.sum(1).any()
  cN[:,f]=nums/(np.maximum(1,size)*denom)
  W+=(shape(p)[:,f]*breadth*avail[:,f]).sum(1)
  a=mask[:,f]
  prev=np.where(a,np.arange(10),-1)
  ix=np.maximum.accumulate(prev,axis=1)[:,np.arange(-1,9)]
  ix=np.where(ix<0,prev.max(1,keepdims=True),ix)
  rot[:,f]=np.take_along_axis(shape(N)[:,f],ix,axis=1)&a
 np.testing.assert_allclose(cN.sum(2),0,atol=2e-15)
 G=(v*cN).sum((1,2))
 np.testing.assert_equal(rot.sum(2),shape(N).sum(2))
 H=4*(p*rot.reshape(N.shape)*(T-t[:,None])).sum(1)
 np.testing.assert_allclose((v*shape(T)*c).sum((1,2)),S,atol=1.e-14)
 out[rows,i]=np.column_stack([m/50,Q/(Q+1.e20*B[rows,i]),n,t,n*t,N.sum(1)/m,T.sum(1)/m,(p*p).sum(1),Z,YS,F,bc,G,Gt,W,4*A,R,S,H,M,D])
 out[~ok]=0.
 return out,ok
def layout(i,z):
 cnt=np.bincount(i,minlength=17)
 ids=np.flatnonzero(cnt>=22)
 varied=np.zeros(21,bool)
 for k in ids:varied|=np.ptp(z[i==k],axis=0)>1e-12
 return cnt,ids,int(sum(varied))
