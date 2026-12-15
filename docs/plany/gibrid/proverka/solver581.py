"""Independent K584 constrained strictly convex QLIKE on coefficient theta."""
from math import fsum
import numpy as np

def mv(A,x):return np.einsum('ij,j->i',A,x)
def gram(A,B):return np.einsum('ni,nj->ij',A,B)

def basis(tasks,z,mode):
 n=len(tasks)
 if mode in ('T','P63'):return np.eye(n)
 horizons=sorted({h for h,t in tasks});names=sorted({t for h,t in tasks})
 H=np.array([[float(h==g) for g in horizons] for h,t in tasks])
 if mode=='V':matrix=H
 elif mode=='P5':matrix=np.column_stack([H,[[float(t==j) for j in names] for h,t in tasks]])
 elif mode=='P22':matrix=np.column_stack([H,H*np.array([z[t] for h,t in tasks])[:,None]])
 else:raise ValueError(mode)
 U,s,V=np.linalg.svd(matrix,full_matrices=False)
 return U[:,s>1e-12*s.max()] if len(s) else np.empty((n,0))

def curvature(tasks):
 index={key:i for i,key in enumerate(tasks)};rows=[]
 a=1/np.log(5.);b=1/np.log(22/5)
 for t in sorted({t for h,t in tasks}):
  if all((h,t) in index for h in (1,5,22)):
   row=np.zeros(len(tasks));row[index[1,t]]=a;row[index[5,t]]=-a-b;row[index[22,t]]=b;rows.append(row)
 return np.array(rows) if rows else np.empty((0,len(tasks)))

def differential(theta,W,A,p,Q):
 d=np.column_stack([-p,1-p]);v=A*np.exp(-d*theta[:,None]);assert np.isfinite(v).all()
 g=np.sum(d*(W-v),axis=1)+22*mv(Q,theta)
 diagonal=np.sum(d*d*v,axis=1)
 return g,diagonal,v,d

def solve(tasks,z,W,A,mode):
 W=np.asarray(W,float);A=np.asarray(A,float);n=len(tasks)
 assert W.shape==A.shape==(n,2) and (W>0).all() and (A>=0).all()
 assert np.isfinite(W).all() and np.isfinite(A).all()
 if n==0:return np.empty(0),dict(norm=0.,rank=0,steps=0)
 p=W[:,1]/W.sum(1);B=basis(tasks,z,mode)
 L=curvature(tasks) if mode=='P63' else np.empty((0,n))
 Q=np.eye(n)+gram(L,L);theta=np.zeros(n);rank=B.shape[1]
 for iteration in range(100):
  g,diagonal,v,d=differential(theta,W,A,p,Q);projected=mv(B.T,g)
  norm=np.linalg.norm(projected)
  if norm<=5e-15:break
  Hess=gram(B,diagonal[:,None]*B)+22*gram(B,np.einsum('ij,jk->ik',Q,B))
  step=mv(B,-np.linalg.solve(Hess,projected))
  rate=1.
  if norm>=1e-6:
   for _ in range(80):
    change=rate*step;shift=d*change[:,None]
    if np.max(abs(shift))<700:
     delta=fsum((v*np.expm1(-shift)+W*shift).ravel())+22*fsum(theta*mv(Q,change))+11*fsum(change*mv(Q,change))
     if delta<0:break
    rate*=.5
   else:raise ArithmeticError('No QLIKE descent')
  new=theta+rate*step
  if np.array_equal(new,theta):break
  theta=new
 else:raise ArithmeticError('Newton did not converge')
 g,_,_,_=differential(theta,W,A,p,Q);norm=np.linalg.norm(mv(B.T,g))
 assert norm<=1e-11,(mode,norm)
 return theta,dict(norm=norm,rank=rank,steps=iteration+1)
