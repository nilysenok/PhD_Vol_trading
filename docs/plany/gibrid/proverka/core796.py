from core795 import *
from math import sqrt
K=22**3
G=sqrt(K*W)
sets=dict(O=[0,1],A=list(range(4)),C=list(range(5)),T=list(range(7)),X=[0,1,2,3,7],Yc=[0,1,2,3,7,8,9])
modes=['L','N','Dg','J']
rules='B XP T P OR'.split()+[k+'_'+v for k in sets for v in modes]
def features(z):
 ok=(z[:,:,0]>0)&(z[:,:,3]>=9)
 f=np.zeros((*ok.shape,10))
 _,q,r,m,A,B,C,T,D,_,Cp,Tp,Dp,_=z[ok].T
 M=m*(m-1);a=A/(22*m)
 f[ok]=np.column_stack([q/22,r/G,a,B/(22**2*m)-a*a,C/(K*M),T/(m*G),D/(K*W*M),Cp/(K*M),Tp/(m*G),Dp/(K*W*M)])
 return f,ok
def layout(i,z):
 cnt=np.bincount(i,minlength=17)
 ids=np.flatnonzero(cnt>=22)
 varied=np.zeros(10,bool)
 for k in ids:varied|=np.ptp(z[i==k],axis=0)>1e-12
 return cnt,ids,int(sum(varied))
def penalty(n,p,mode):
 if mode=='J':c=44*np.eye(n)-22/n
 else:c=dict(L=22,N=44,Dg=44-22/n)[mode]*np.eye(n)
 return np.kron(c,np.eye(p))
def mult(m,b):return np.einsum('ij,j->i',m,b)
def calc(a,q,b,pen):
 n,m,r=a.shape
 w=q*np.exp(-np.einsum('ijr,ir->ij',a,b))
 g=np.einsum('ijr,ij->ir',a,1-w).ravel()+mult(pen,b.ravel())
 H=pen.copy()
 mats=np.einsum('ijr,ijs,ij->irs',a,a,w)
 for i,mat in enumerate(mats):H[i*r:i*r+r,i*r:i*r+r]+=mat
 return g,H,w
def fit(a,q,mode):
 n,m,r=a.shape
 b=np.zeros((n,r));pen=penalty(n,r,mode)
 for step in range(60):
  g,H,w=calc(a,q,b,pen)
  norm=sqrt(sum(g*g))
  if norm<=1e-12:return b,norm
  u=np.linalg.solve(H,g).reshape(b.shape)
  t=1.
  for j in range(80):
   move=-t*u
   e=np.einsum('ijr,ir->ij',a,move)
   if e.min()>=-100:
    delta=(w*np.expm1(-e)+e).sum()+sum(move.ravel()*mult(pen,(b+move/2).ravel()))
    if delta<=0 or (norm<1e-7 and np.linalg.norm(calc(a,q,b+move,pen)[0])<norm):
     b+=move;break
   t/=2
  else:raise ArithmeticError('step')
 raise ArithmeticError('newton')
def project(x,mean,ok,b):
 return np.where(ok,mult(x-mean,b),0.)
